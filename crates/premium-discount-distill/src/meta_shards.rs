//! Versioned MCD1/MCT1 cleanroom shard codecs shared with `meta_shard_io.py`.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use premium_discount_schema::{MetaDomainKind, RouteOpKind, SlotPresence};

use crate::mcth::{McthBridgeInput, McthStep};

const VERSION: u32 = 1;
const MCDH_MAGIC: &[u8; 4] = b"MCD1";
const MCTH_MAGIC: &[u8; 4] = b"MCT1";
const SLOT_DIMS: [usize; 4] = [768, 384, 256, 128];

#[derive(Debug, Clone, PartialEq)]
pub struct McdhShardRecord {
    pub presence: SlotPresence,
    pub topo_stage: u8,
    pub domain: MetaDomainKind,
    pub env_tier: u8,
    pub privacy_locked: bool,
    pub dag_epoch: u32,
    pub puzzle_substate: u32,
    pub ruleset: u16,
    pub neg_kind: u8,
    pub slot_v: Vec<f32>,
    pub slot_s: Vec<f32>,
    pub slot_x: Vec<f32>,
    pub slot_t: Vec<f32>,
    pub target: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct McthShardRecord {
    pub steps: Vec<McthStep>,
    pub bridge: Option<McthBridgeInput>,
    pub topo_stage: u8,
    pub route_op: RouteOpKind,
    pub domain: MetaDomainKind,
    pub target_course: Vec<f32>,
    pub target_jepa: Vec<f32>,
    pub target_aux: Vec<f32>,
}

fn read_u8(r: &mut impl Read) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16(r: &mut impl Read) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32s(r: &mut impl Read, n: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

fn write_f32s(w: &mut impl Write, values: &[f32]) -> Result<()> {
    for &v in values {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn domain_from_index(index: u8) -> Result<MetaDomainKind> {
    MetaDomainKind::from_index(index as usize)
        .ok_or_else(|| anyhow::anyhow!("invalid domain index {index}"))
}

fn route_from_index(index: u8) -> RouteOpKind {
    match index {
        1 => RouteOpKind::ParallelCompare,
        2 => RouteOpKind::ExecuteToConsult,
        3 => RouteOpKind::AuthInterruptResume,
        4 => RouteOpKind::AccessibilityRelay,
        _ => RouteOpKind::ConsultToExecute,
    }
}

fn route_index(route: RouteOpKind) -> u8 {
    match route {
        RouteOpKind::ConsultToExecute => 0,
        RouteOpKind::ParallelCompare => 1,
        RouteOpKind::ExecuteToConsult => 2,
        RouteOpKind::AuthInterruptResume => 3,
        RouteOpKind::AccessibilityRelay => 4,
        RouteOpKind::HandoffBaton => 4,
        RouteOpKind::Isolated => 0,
    }
}

pub fn write_mcdh(path: &Path, records: &[McdhShardRecord]) -> Result<()> {
    let mut w = File::create(path).with_context(|| format!("create {}", path.display()))?;
    w.write_all(MCDH_MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&(records.len() as u32).to_le_bytes())?;
    for rec in records {
        let mask = rec.presence.v as u8
            | ((rec.presence.s as u8) << 1)
            | ((rec.presence.x as u8) << 2)
            | ((rec.presence.t as u8) << 3);
        w.write_all(&[
            mask,
            rec.topo_stage,
            rec.domain.index() as u8,
            rec.env_tier,
            rec.privacy_locked as u8,
        ])?;
        w.write_all(&rec.dag_epoch.to_le_bytes())?;
        w.write_all(&rec.puzzle_substate.to_le_bytes())?;
        w.write_all(&rec.ruleset.to_le_bytes())?;
        w.write_all(&[rec.neg_kind])?;
        for (values, dim) in [
            (&rec.slot_v, SLOT_DIMS[0]),
            (&rec.slot_s, SLOT_DIMS[1]),
            (&rec.slot_x, SLOT_DIMS[2]),
            (&rec.slot_t, SLOT_DIMS[3]),
        ] {
            if values.len() != dim {
                bail!("MCDH slot len {} != {dim}", values.len());
            }
            write_f32s(&mut w, values)?;
        }
        if rec.target.len() != 768 {
            bail!("MCDH target len {} != 768", rec.target.len());
        }
        write_f32s(&mut w, &rec.target)?;
    }
    Ok(())
}

pub fn read_mcdh(path: &Path) -> Result<Vec<McdhShardRecord>> {
    let mut r = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MCDH_MAGIC {
        bail!("invalid MCDH magic");
    }
    if read_u32(&mut r)? != VERSION {
        bail!("unsupported MCDH version");
    }
    let count = read_u32(&mut r)? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mask = read_u8(&mut r)?;
        let topo_stage = read_u8(&mut r)?;
        let domain = domain_from_index(read_u8(&mut r)?)?;
        let env_tier = read_u8(&mut r)?;
        let privacy_locked = read_u8(&mut r)? != 0;
        let dag_epoch = read_u32(&mut r)?;
        let puzzle_substate = read_u32(&mut r)?;
        let ruleset = read_u16(&mut r)?;
        let neg_kind = read_u8(&mut r)?;
        let slot_v = read_f32s(&mut r, 768)?;
        let slot_s = read_f32s(&mut r, 384)?;
        let slot_x = read_f32s(&mut r, 256)?;
        let slot_t = read_f32s(&mut r, 128)?;
        let target = read_f32s(&mut r, 768)?;
        out.push(McdhShardRecord {
            presence: SlotPresence {
                v: mask & 1 != 0,
                s: mask & 2 != 0,
                x: mask & 4 != 0,
                t: mask & 8 != 0,
            },
            topo_stage,
            domain,
            env_tier,
            privacy_locked,
            dag_epoch,
            puzzle_substate,
            ruleset,
            neg_kind,
            slot_v,
            slot_s,
            slot_x,
            slot_t,
            target,
        });
    }
    Ok(out)
}

pub fn write_mcth(path: &Path, records: &[McthShardRecord]) -> Result<()> {
    let mut w = File::create(path).with_context(|| format!("create {}", path.display()))?;
    w.write_all(MCTH_MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&(records.len() as u32).to_le_bytes())?;
    for rec in records {
        if rec.steps.is_empty() || rec.steps.len() > 10 {
            bail!("MCTH steps must be 1..10");
        }
        w.write_all(&[
            rec.steps.len() as u8,
            rec.bridge.is_some() as u8,
            rec.topo_stage,
            route_index(rec.route_op),
            rec.domain.index() as u8,
        ])?;
        for t in 0..10 {
            if let Some(step) = rec.steps.get(t) {
                if step.z.len() != 256 || step.kinematic_epoch.len() != 128 {
                    bail!("bad MCTH step shape");
                }
                write_f32s(&mut w, &step.z)?;
                write_f32s(&mut w, &step.kinematic_epoch)?;
            } else {
                write_f32s(&mut w, &vec![0.0; 256])?;
                write_f32s(&mut w, &vec![0.0; 128])?;
            }
        }
        let empty_bridge = McthBridgeInput {
            h_prev: vec![0.0; 256],
            route_op: rec.route_op,
            target_domain: rec.domain,
            decay: vec![0.0; 64],
        };
        let bridge = rec.bridge.as_ref().unwrap_or(&empty_bridge);
        if bridge.h_prev.len() != 256 || bridge.decay.len() != 64 {
            bail!("bad MCTH bridge shape");
        }
        write_f32s(&mut w, &bridge.h_prev)?;
        write_f32s(&mut w, &bridge.decay)?;
        for (values, dim) in [
            (&rec.target_course, 256),
            (&rec.target_jepa, 256),
            (&rec.target_aux, 32),
        ] {
            if values.len() != dim {
                bail!("bad MCTH target shape");
            }
            write_f32s(&mut w, values)?;
        }
    }
    Ok(())
}

pub fn read_mcth(path: &Path) -> Result<Vec<McthShardRecord>> {
    let mut r = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MCTH_MAGIC {
        bail!("invalid MCTH magic");
    }
    if read_u32(&mut r)? != VERSION {
        bail!("unsupported MCTH version");
    }
    let count = read_u32(&mut r)? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let n_steps = read_u8(&mut r)? as usize;
        let has_bridge = read_u8(&mut r)? != 0;
        let topo_stage = read_u8(&mut r)?;
        let route_op = route_from_index(read_u8(&mut r)?);
        let domain = domain_from_index(read_u8(&mut r)?)?;
        if n_steps == 0 || n_steps > 10 {
            bail!("invalid MCTH step count {n_steps}");
        }
        let mut all_steps = Vec::with_capacity(10);
        for _ in 0..10 {
            all_steps.push(McthStep {
                z: read_f32s(&mut r, 256)?,
                kinematic_epoch: read_f32s(&mut r, 128)?,
            });
        }
        let h_prev = read_f32s(&mut r, 256)?;
        let decay = read_f32s(&mut r, 64)?;
        let target_course = read_f32s(&mut r, 256)?;
        let target_jepa = read_f32s(&mut r, 256)?;
        let target_aux = read_f32s(&mut r, 32)?;
        out.push(McthShardRecord {
            steps: all_steps.into_iter().take(n_steps).collect(),
            bridge: has_bridge.then_some(McthBridgeInput {
                h_prev,
                route_op,
                target_domain: domain,
                decay,
            }),
            topo_stage,
            route_op,
            domain,
            target_course,
            target_jepa,
            target_aux,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcdh_and_mcth_shards_round_trip_with_python_layout() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("pd-meta-shards-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let mcdh = vec![McdhShardRecord {
            presence: SlotPresence {
                v: true,
                s: true,
                x: false,
                t: true,
            },
            topo_stage: 2,
            domain: MetaDomainKind::WebDocument,
            env_tier: 0,
            privacy_locked: false,
            dag_epoch: 1,
            puzzle_substate: 0,
            ruleset: 3,
            neg_kind: 4,
            slot_v: vec![0.1; 768],
            slot_s: vec![0.2; 384],
            slot_x: vec![0.3; 256],
            slot_t: vec![0.4; 128],
            target: vec![0.5; 768],
        }];
        let p = dir.join("x.mcdh");
        write_mcdh(&p, &mcdh)?;
        assert_eq!(read_mcdh(&p)?, mcdh);

        let mcth = vec![McthShardRecord {
            steps: vec![McthStep {
                z: vec![0.1; 256],
                kinematic_epoch: vec![0.2; 128],
            }],
            bridge: Some(McthBridgeInput {
                h_prev: vec![0.3; 256],
                route_op: RouteOpKind::ConsultToExecute,
                target_domain: MetaDomainKind::PixelEmbodied,
                decay: vec![0.4; 64],
            }),
            topo_stage: 7,
            route_op: RouteOpKind::ConsultToExecute,
            domain: MetaDomainKind::PixelEmbodied,
            target_course: vec![0.5; 256],
            target_jepa: vec![0.6; 256],
            target_aux: vec![0.7; 32],
        }];
        let p = dir.join("x.mcth");
        write_mcth(&p, &mcth)?;
        assert_eq!(read_mcth(&p)?, mcth);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
