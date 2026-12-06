//! Drop a small horizontal sheet with its left edge fixed.
use nedo_cpu::{ClothMaterial, ClothModel, ContactFreeCloth, LearnedOptimizer, StepSettings};

fn main() -> Result<(), nedo_cpu::Error> {
    let (width, height) = (4, 3);
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut pinned = Vec::new();
    for row in 0..height {
        for col in 0..width {
            positions.push([col as f32 * 0.05, 0.0, row as f32 * 0.05]);
            pinned.push(col == 0);
            if col + 1 < width && row + 1 < height {
                let i = row * width + col;
                faces.extend([[i, i + width, i + width + 1], [i, i + width + 1, i + 1]]);
            }
        }
    }
    let model = ClothModel::new(&positions, &faces, ClothMaterial::default())?;
    let mut cloth =
        ContactFreeCloth::new(model, positions, vec![[0.0; 3]; width * height], pinned)?;
    let network = LearnedOptimizer::pretrained()?;
    let settings = StepSettings::default();
    println!("step,time_s,free_corner_y_m,residual_rms_N");
    for i in 1..=12 {
        let report = cloth.step(&network, settings)?;
        println!(
            "{i},{:.6},{:.7},{:.6e}",
            i as f32 * settings.dt,
            cloth.positions()[width * height - 1][1],
            report.residual_rms
        );
    }
    Ok(())
}
