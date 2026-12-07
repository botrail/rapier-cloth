//! Rapier end-effector command example using the same task as the implicit live scene.
#[path = "support/implicit_fixture.rs"]
mod implicit_fixture;
#[path = "support/implicit_options.rs"]
mod implicit_options;
#[path = "support/implicit_robot.rs"]
mod implicit_robot;
use implicit_robot::{RobotTowel, TowelSolver};
#[cfg(feature = "nedo")]
use rapier_cloth::NedoModel;
use rapier_cloth::{ImplicitExecution, Real};
use serde_json::json;
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut variant = String::from("nominal");
    let mut output = None;
    let mut solver = TowelSolver::Implicit;
    #[cfg(feature = "nedo")]
    let mut nedo_model = None;
    let mut substeps = None;
    let mut workers = 4;
    let mut cap_policy = implicit_options::CapPolicy::Strict;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--solver" => {
                solver = match args.next().as_deref() {
                    Some("implicit") => TowelSolver::Implicit,
                    Some("xpbd") => TowelSolver::Xpbd,
                    #[cfg(feature = "nedo")]
                    Some("nedo") => TowelSolver::Nedo(NedoModel::default()),
                    _ => {
                        return Err("choose implicit, xpbd, or nedo (requires feature nedo)".into());
                    }
                }
            }
            #[cfg(feature = "nedo")]
            "--nedo-model" => {
                nedo_model = Some(match args.next().as_deref() {
                    Some("full") => NedoModel::Full,
                    Some("compact") => NedoModel::Compact,
                    _ => return Err("--nedo-model requires full or compact".into()),
                });
            }
            "--substeps" => {
                substeps = Some(
                    args.next()
                        .ok_or("--substeps needs a count")?
                        .parse::<usize>()?,
                )
            }
            "--cap-policy" => cap_policy = implicit_options::CapPolicy::parse(args.next())?,
            "--case" => variant = args.next().ok_or("--case requires a name")?,
            "--output" => output = Some(args.next().ok_or("--output requires a new path")?),
            "--workers" => {
                workers = args
                    .next()
                    .ok_or("--workers requires 1 or 4")?
                    .parse::<usize>()?;
                if ![1, 4].contains(&workers) {
                    return Err("--workers requires 1 or 4".into());
                }
            }
            "--help" => {
                println!(
                    "robot_towel_implicit [--solver implicit|xpbd|nedo] [--nedo-model full|compact] [--substeps N] [--case NAME] [--cap-policy strict|approximate] [--workers 1|4] [--output NEW.jsonl]"
                );
                println!("Cases: {}", implicit_fixture::CASES.join(", "));
                return Ok(());
            }
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    #[cfg(feature = "nedo")]
    if let Some(model) = nedo_model {
        if !matches!(solver, TowelSolver::Nedo(_)) {
            return Err("--nedo-model requires --solver nedo".into());
        }
        solver = TowelSolver::Nedo(model);
    }
    let execution = if workers == 4 {
        ImplicitExecution::Parallel4
    } else {
        ImplicitExecution::Serial
    };
    let substeps = substeps.unwrap_or(match solver {
        TowelSolver::Implicit => 1,
        TowelSolver::Xpbd => 24,
        #[cfg(feature = "nedo")]
        TowelSolver::Nedo(_) => 8,
    });
    let mut task = RobotTowel::with_solver(&variant, execution, cap_policy, solver, substeps)?;
    let writer: Box<dyn Write> = if let Some(path) = output {
        Box::new(OpenOptions::new().write(true).create_new(true).open(path)?)
    } else {
        Box::new(std::io::sink())
    };
    let mut out = BufWriter::new(writer);
    writeln!(
        out,
        "{}",
        json!({"kind":"config","solver":solver.name(),"nedo_model":solver.nedo_model_name(),"substeps":substeps,"control":"rapier_end_effectors","case":variant,"workers":(solver==TowelSolver::Implicit).then_some(workers),
        "cap_policy":cap_policy,"h":task.input.h,"thickness":task.input.thickness,"commands":task.input.targets.len(),"x":task.input.x,"faces":task.input.faces,"grasp":task.input.grasp})
    )?;
    let mut window = vec![];
    let mut floor_penetration: Real = 0.0;
    while !task.finished() {
        if let Err(error) = task.tick() {
            writeln!(
                out,
                "{}",
                json!({"kind":"failure","step":task.step+1,"accepted_step":task.step,"committed":false,"error":error})
            )?;
            out.flush()?;
            return Err(error.into());
        }
        let x = task.positions();
        floor_penetration = floor_penetration.max(
            x.iter()
                .map(|p| task.input.thickness * 0.5 - p.y)
                .fold(0.0, Real::max),
        );
        if task.step as Real * task.input.h >= 7.5 - 1e-9 {
            window.push(x.clone());
        }
        let poses = [task.pose(0), task.pose(1)].map(
            |p| json!({"translation":p.translation.to_array(),"rotation":p.rotation.to_array()}),
        );
        #[cfg(feature="nedo")]
        let nedo = task.report.nedo.map(|r| json!({"residual_rms_N":r.cloth.residual_rms, "rigid_pairs":r.contact.active_pairs,
            "active_vt":r.self_contact.active_vt,"active_ee":r.self_contact.active_ee,"truncated_vertex_updates":r.dat.truncated_vertex_updates}));
        #[cfg(not(feature = "nedo"))]
        let nedo = serde_json::Value::Null;
        writeln!(
            out,
            "{}",
            json!({"kind":"step","nedo_last_substep":nedo,"sample":task.sample(),"x":x.iter().map(|p|p.to_array()).collect::<Vec<_>>(),
            "v":task.world.cloth(task.cloth)?.velocities().iter().map(|v|v.to_array()).collect::<Vec<_>>(),
            "held_particles":task.held_particles(),"grippers":poses,
            "candidate_pairs":task.report.surface_collision.candidate_pairs,"ccd_checks":task.report.surface_collision.ccd_checks})
        )?;
        out.flush()?;
    }
    let x = task.positions();
    let drift = x
        .iter()
        .zip(&window[0])
        .map(|(a, b)| a.distance(*b))
        .fold(0.0, Real::max);
    let settled = task
        .samples
        .iter()
        .filter(|s| s.time >= 7.5 - 1e-9)
        .all(|s| s.held_vertices == 0 && s.rms_speed < 0.001 && s.max_speed < 0.005)
        && drift < 0.001;
    let fold = (x
        .iter()
        .zip(&task.input.x)
        .map(|(p, r)| (p.x - r[0]).powi(2) + (p.z + r[2].abs()).powi(2))
        .sum::<Real>()
        / x.len() as Real)
        .sqrt();
    let extension = task
        .samples
        .iter()
        .map(|s| s.max_edge_extension)
        .fold(0.0, Real::max);
    let mut times: Vec<_> = task.samples.iter().map(|s| s.physics_ms).collect();
    times.sort_by(f64::total_cmp);
    let summary = json!({"kind":"completed","solver":solver.name(),"nedo_model":solver.nedo_model_name(),"substeps":substeps,"steps":task.step,"approximate_steps":task.approximate_steps,"settled":settled,"max_floor_penetration_m":floor_penetration,"quality_passed":settled && fold <= 0.03 && extension <= 0.03,"final_window_drift":drift,
        "planar_fold_rms_error":fold,"max_edge_extension":extension,"simulation_wall_seconds":times.iter().sum::<f64>()/1000.0,
        "p95_step_ms":times[(times.len()-1)*95/100],"max_step_ms":times.last(),"held_vertices":task.held_particles().len()});
    writeln!(out, "{summary}")?;
    out.flush()?;
    println!("{summary}");
    if !settled || fold > 0.03 || extension > 0.03 {
        return Err("robot towel did not meet the task checks".into());
    }
    Ok(())
}
