use std::error::Error;
use std::fs;
use std::fs::File;
use std::io::Write; 

use bzip2::Compression;
use bzip2::write::BzEncoder;
use clap::Parser;
use serde::{Deserialize, Serialize};
use quick_xml::de;

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Algo {
	#[serde(rename = "@nchunksperloop")]
	nchunksperloop: usize,
	#[serde(default, rename = "gpu")]
	gpus: Vec<Gpu>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Gpu {
	#[serde(rename = "@id")]
	id: u32,
	#[serde(default, rename = "tb")]
	ports: Vec<Port>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Port {
	#[serde(rename = "@send")]
	send: i16,
	#[serde(rename = "@recv")]
	recv: i16,
	#[serde(default, rename = "step")]
	steps: Vec<Step>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Step {
	#[serde(rename = "@s")]
	s: u64,
	#[serde(rename = "@srcoff")]	
	srcoff: u32,
}

struct TraceHeader {
	magic: u32,
	version: f32,
	bench_name: [u8; 30],
	num_nodes: u32,
	// 1B pad here
	num_cycles: u64,
	num_packets: u64,
	notes_length: u32,
	num_regions: u32,
	// 8B pad here
	// Doesn't support notes now, one region head
	seek_offset: u64,
}

/// Netrace v2.0 header layout: magic(4) + version(4) + bench_name(30) + num_nodes(4) +
/// num_cycles(8) + num_packets(8) + notes_length(4) + num_regions(4) + padding(8) +
/// seek_offset(8) + region_num_cycles(8) + region_num_packets(8) = 98 bytes.
impl TraceHeader {
	fn into_bytes(&self) -> Vec<u8> {
		let mut bytes: Vec<u8> = Vec::new();
		bytes.extend(self.magic.to_le_bytes().into_iter());
		bytes.extend(self.version.to_le_bytes().into_iter());
		bytes.extend(&self.bench_name);
		bytes.extend(self.num_nodes.to_le_bytes().into_iter());
		bytes.extend(self.num_cycles.to_le_bytes().into_iter());
		bytes.extend(self.num_packets.to_le_bytes().into_iter());
		bytes.extend(self.notes_length.to_le_bytes().into_iter());
		bytes.extend(self.num_regions.to_le_bytes().into_iter());
		bytes.extend([0u8; 8].into_iter());
		bytes.extend(self.seek_offset.to_le_bytes().into_iter());
		bytes.extend(self.num_cycles.to_le_bytes().into_iter());
		bytes.extend(self.num_packets.to_le_bytes().into_iter());
		bytes
	}
}

struct TracePacket {
	// step number
	cycle: u64,
	// packet id
	id: u32,
	// shuold be equal to srcoff?
	addr: u32,
	// fix to 6 (wb request) for now
	ptype: u8,
	src: u32,
	dst: u32,
	// fix to 3 (mem ctrller) for now
	node_types: u8,
	deps: Vec<u32>,
}

impl TracePacket {
	fn into_bytes(&self) -> Vec<u8> {
		let mut bytes: Vec<u8> = Vec::new();
		bytes.extend(self.cycle.to_le_bytes().into_iter());
		bytes.extend(self.id.to_le_bytes().into_iter());
		bytes.extend(self.addr.to_le_bytes().into_iter());
		bytes.push(self.ptype);
		bytes.extend(self.src.to_le_bytes().into_iter());
		bytes.extend(self.dst.to_le_bytes().into_iter());
		bytes.push(self.node_types);
		bytes.push(self.deps.len() as u8);
		if self.deps.len() > 0 {
			for dep in self.deps.iter() {
				bytes.extend(dep.to_le_bytes().into_iter());
			}
		}
		bytes
	}
}

fn digest_schedule(fname: &str) -> Result<Algo, Box<dyn Error>> {
	let schedule_file = fs::read_to_string(fname)?;
	let schedule: Algo = de::from_str(&schedule_file)?;
	Ok(schedule)
}

fn find_step(schedule: &Algo) -> u64 {
	let mut max_step: u64 = 0;
	for gpu in schedule.gpus.iter() {
		for port in gpu.ports.iter() {
			if port.steps[port.steps.len() - 1].s > max_step {
				max_step = port.steps[port.steps.len() - 1].s;
			}
		}
	}
	max_step
}

// trace, steps, packets
fn build_trace(schedule: &Algo) -> (Vec<TracePacket>, u64, u32) {
	let mut trace: Vec<TracePacket> = Vec::new();
	let mut packet_id: u32 = 0;
	// each node, chunk received from packet id
	let mut receive_tracker: Vec<Vec<Option<u32>>> = Vec::new();
	receive_tracker.resize_with(
		schedule.gpus.len(),
		|| vec![None; schedule.nchunksperloop],
	);
	for time in 0..(find_step(schedule) + 1) {
		for gpu in schedule.gpus.iter() {
			for port in gpu.ports.iter() {
				if port.send == -1 { continue; }
				for step in port.steps.iter() {
					if step.s < time { continue; }
					if step.s > time { break; }
					let curr_packet = TracePacket {
						cycle: time,
						id: packet_id,
						addr: step.srcoff,
						ptype: 6,
						src: gpu.id.try_into().unwrap(),
						dst: port.send.try_into().unwrap(),
						node_types: 3,
						deps: Vec::new(),
					};
					// deal with deps here
					let chunk_id = curr_packet.addr as usize;
					let recv_node = curr_packet.dst as usize;
					let send_node = curr_packet.src as usize;
					// do lookup
					if let Some(from_id) = receive_tracker[send_node][chunk_id].as_ref() {
						trace[*from_id as usize].deps.push(packet_id);
					}
					// update tracking table
					receive_tracker[recv_node][chunk_id] = Some(packet_id);
					trace.push(curr_packet);
					packet_id += 1;
				}
			}
		}
	}
	(trace, find_step(schedule), packet_id)
}

fn build_onestep(num_nodes: u32) -> Vec<TracePacket> {
	let mut trace: Vec<TracePacket> = Vec::new();
	let mut packet_id: u32 = 0;
	for from_node in 0..num_nodes {
		for to_node in 0..num_nodes {
			if from_node == to_node { continue; }
			packet_id += 1;
			let packet = TracePacket {
				cycle: 0,
				id: packet_id,
				addr: packet_id,
				ptype: 6,
				src: from_node,
				dst: to_node,
				node_types: 3,
				deps: Vec::new(),
			};
			trace.push(packet);
		}
	}
	trace
}

fn write_trace(fname: &str, trace: &[TracePacket], nodes: u32, steps: u64, packets: u32) -> Result<(), Box<dyn Error>> {
	let f = File::create(fname)?;
	let mut compressor = BzEncoder::new(f, Compression::best());
	let header = TraceHeader {
		magic: 0x484A5455,
		version: 2.0,
		bench_name: [0; 30],
		num_nodes: nodes,
		num_cycles: steps + 1,
		num_packets: packets as u64,
		notes_length: 0,
		num_regions: 1,
		seek_offset: 98 as u64,
	};
	compressor.write_all(&header.into_bytes())?;
	for t in trace {
		compressor.write_all(&t.into_bytes())?;
	}
	loop {
		match compressor.try_finish() {
			Ok(_) => break,
			Err(_) => continue,
		}
	}
	Ok(())
}

#[derive(clap::Subcommand, Clone, Debug)]
enum BuildType {
	/// One step, inject all N(N-1) packets at time 0
	Onestep {
		/// Number of nodes
		num_nodes: u32,
		output_file: String,
	},
	/// Convert XML schedule
	Ccl {
		/// Path to xml schedule file
		schedule_file: String,
		output_file: String,
	},
}

#[derive(Parser)]
#[command(name = "msccl-to-netrace")]
#[command(about = "Convert MSCCL XML schedule to Netrace trace file.")]
struct CliArgs {
	#[command(subcommand)]
	build_type: BuildType,
}

fn main() -> Result<(), Box<dyn Error>> {
	let args = CliArgs::parse();

	match args.build_type {
		BuildType::Onestep { num_nodes, output_file } => {
			let trace = build_onestep(num_nodes);
			let steps: u64 = 0;
			let packets: u32 = (num_nodes as u32) * ((num_nodes as u32) - 1);
			write_trace(&output_file, &trace, num_nodes, steps, packets)?;
		}
		BuildType::Ccl { schedule_file, output_file } => {
			let schedule = digest_schedule(&schedule_file)?;
			let (trace, steps, packets) = build_trace(&schedule);
			write_trace(&output_file, &trace, schedule.gpus.len() as u32, steps, packets)?;
		}
	}
	Ok(())
}