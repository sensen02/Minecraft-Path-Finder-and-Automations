use std::collections::HashMap;
use super::pathfinding::*;
use std::sync::{LazyLock, Mutex};
use crate::get_block;
use super::utils::{HARDNESS, block_state_name, block_to_chunk_id};
use std::fs;

use serde::{Serialize, Deserialize};

// ============ Data Structures ============

pub static LAST_CENTER_CHUNK: LazyLock<Mutex<Option<(i32, i32)>>> = LazyLock::new(|| Mutex::new(None));
pub static PRECOMPUTED_ELLIPSOIDS: LazyLock<Mutex<Vec<Ellipsoid>>> = LazyLock::new(|| Mutex::new(Vec::new()));

pub fn check_chunk_update(pos: (f64, f64, f64)) {
    let (tx, tz, _, _) = block_to_chunk_id(pos.0 as i32, pos.2 as i32);
    
    let mut last_chunk = LAST_CENTER_CHUNK.lock().unwrap();
    if last_chunk.is_none() || *last_chunk != Some((tx, tz)) {
        *last_chunk = Some((tx, tz));
        
        let player_y = pos.1;
        tokio::spawn(async move {
            println!("[Precomputing] Player entered chunk ({}, {}). Pre-fitting GMM ellipsoids offline...", tx, tz);
            
            // 1. Ensure all chunks in a 5x5 region around the player are preloaded and cached
            let chunk_range = 2; // 5x5 chunks
            for dx in -chunk_range..=chunk_range {
                for dz in -chunk_range..=chunk_range {
                    store_chunk_data(tx + dx, tz + dz);
                }
            }

            // 2. Build local voxel grid for the 5x5 chunk region (80x80 blocks)
            // Limit height to player_y +/- 40 blocks (total height = 80)
            let size = 80;
            let height = 80;
            
            let min_x = (tx - chunk_range) * 16;
            let min_y = (player_y - 40.0).floor() as i32;
            let min_z = (tz - chunk_range) * 16;

            let mut voxel_grid = vec![0u8; (size * height * size) as usize];
            for x in 0..size {
                for z in 0..size {
                    let wx = min_x + x;
                    let wz = min_z + z;
                    
                    let surface_y = get_heightmap_from_cache(wx, wz);
                    
                    for y in 0..height {
                        let wy = min_y + y;
                        let idx = (x * height * size + y * size + z) as usize;
                        if get_block_from_cache(wx, wy, wz) == 0 && wy <= surface_y + 10 {
                            voxel_grid[idx] = 1;
                        }
                    }
                }
            }

            // 3. Run connected components, Poisson disk sampling, KMeans, and EM GMM fitting
            let (component_labels, num_components, touches_boundary) = find_connected_components(&voxel_grid, size, height);
            if num_components > 0 {
                let samples = poisson_disk_sample(&voxel_grid, &component_labels, size, height, 3.3);
                if !samples.is_empty() {
                    let clusters = run_k_means(&samples, &component_labels, size, height, 5);
                    if !clusters.is_empty() {
                        let optimized = optimize_ellipsoids(&samples, &component_labels, &touches_boundary, size, height, clusters, 6, 3.3);
                        
                        // Convert optimized ellipsoids to world coordinates
                        let mut world_ellipsoids = Vec::new();
                        for mut c in optimized {
                            c.center = (
                                c.center.0 + min_x as f64,
                                c.center.1 + min_y as f64,
                                c.center.2 + min_z as f64,
                            );
                            world_ellipsoids.push(c);
                        }

                        // Store in the global static cache
                        *PRECOMPUTED_ELLIPSOIDS.lock().unwrap() = world_ellipsoids;
                        println!("[Precomputing] Pre-fit completed. Cached {} GMM ellipsoids.", PRECOMPUTED_ELLIPSOIDS.lock().unwrap().len());
                    }
                }
            }
        });
    }
}


#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ellipsoid {
    pub is_complete: bool,
    pub center: (f64, f64, f64),
    pub points_indices: Vec<usize>,
    pub component_label: i32,
    pub covariance: [[f64; 3]; 3],
    pub axes: [f64; 3],
    pub rotation: [[f64; 3]; 3],
}

pub struct ChunkData {
    pub is_cal: bool,
    pub hight_map: [i32; 16 * 16], //高度图
    pub block: Box<[u8; 16 * 16 * 384]>, //储存硬度
}

impl Default for ChunkData {
    fn default() -> Self {
        ChunkData {
            is_cal: false,
            hight_map: [0; 256],
            block: Box::new([0u8; 16 * 16 * 384]),
        }
    }
}

static CHUNK_CACHE: LazyLock<Mutex<HashMap<(i32, i32), ChunkData>>> = LazyLock::new(|| {
    Mutex::new(HashMap::new())
});

// 储存区块
pub fn store_chunk_data(tx: i32, tz: i32) {
    let mut cache = CHUNK_CACHE.lock().unwrap();
    if cache.contains_key(&(tx, tz)) {
        return;
    }

    let mut chunk_data = ChunkData::default();
    
    for x in 0..16 {
        for z in 0..16 {
            let ux = x + tx * 16;
            let uz = z + tz * 16;
            
            // 扫描最高非空气方块
            let mut surf_y = -64;
            for y in (0..384).rev() {
                let wy = y as i32 - 64;
                if let Some(block) = get_block(ux, wy, uz) {
                    let block_name = block_state_name(&block);
                    if block_name != "minecraft:air" {
                        surf_y = wy;
                        break;
                    }
                }
            }
            chunk_data.hight_map[x as usize * 16 + z as usize] = surf_y;

            for y in 0..384 {
                let wy = y as i32 - 64;
                if let Some(block) = get_block(ux, wy, uz) {
                    let block_name = block_state_name(&block);
                    let index = (y as usize * 256) + (z as usize * 16) + x as usize;
                    let hardness = HARDNESS.lock().unwrap().get(&block_name).cloned().unwrap_or(0.0);
                    // 0 = Air, 1 = Solid
                    chunk_data.block[index] = if hardness > 0.0 { 1 } else { 0 };
                }
            }
        }
    }
    
    chunk_data.is_cal = true;
    cache.insert((tx, tz), chunk_data);
}

pub fn get_block_from_cache(x: i32, y: i32, z: i32) -> u8 {
    let tx = x >> 4;
    let tz = z >> 4;
    let lx = (x & 15) as usize;
    let lz = (z & 15) as usize;
    let ly = (y + 64).clamp(0, 383) as usize;

    store_chunk_data(tx, tz);
    let cache = CHUNK_CACHE.lock().unwrap();
    let chunk = cache.get(&(tx, tz)).unwrap();
    let index = (ly * 256) + (lz * 16) + lx;
    chunk.block[index]
}

pub fn get_heightmap_from_cache(x: i32, z: i32) -> i32 {
    let tx = x >> 4;
    let tz = z >> 4;
    let lx = (x & 15) as usize;
    let lz = (z & 15) as usize;

    store_chunk_data(tx, tz);
    let cache = CHUNK_CACHE.lock().unwrap();
    let chunk = cache.get(&(tx, tz)).unwrap();
    chunk.hight_map[lx * 16 + lz]
}


// ============ Perlin Noise Generator ============

pub struct ImprovedNoise {
    perm: [u8; 512],
}

impl ImprovedNoise {
    pub fn new() -> Self {
        let p: [u8; 256] = [
            151,160,137,91,90,15,
            131,13,201,95,96,53,194,233, 7,225,140,36,103,30,69,142, 8,99,37,240,21,10,23,
            190, 6,148,247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,57,177,33,
            88,237,149,56,87,174,20,125,136,171,168, 68,175,74,165,71,134,139,48,27,166,
            77,146,158,231,83,111,229,122,60,211,133,230,220,105,92,41,55,46,245,40,244,
            102,143,54, 65,25,63,161, 1,216,80,73,209,76,132,187,208, 89,18,169,200,196,
            135,130,116,188,159,86,164,100,109,198,173,186, 3,64,52,217,226,250,124,123,
            5,202,38,147,118,126,255,82,85,212,207,206,59,227,47,16,58,17,182,189,28,42,
            223,183,170,213,119,248,152, 2,44,154,163, 70,221,153,101,155,167, 43,172,9,
            129,22,39,253, 19,98,108,110,79,113,224,232,178,185, 112,104,218,246,97,228,
            251,34,242,193,238,210,144,12,191,179,162,241, 81,51,145,235,249,14,239,107,
            49,192,214, 31,181,199,106,157,184, 84,204,176,115,121,50,45,127, 4,150,254,
            138,236,205,93,222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180
        ];
        let mut perm = [0u8; 512];
        for i in 0..512 {
            perm[i] = p[i & 255];
        }
        ImprovedNoise { perm }
    }

    fn fade(&self, t: f64) -> f64 {
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    fn lerp(&self, t: f64, a: f64, b: f64) -> f64 {
        a + t * (b - a)
    }

    fn grad(&self, hash: u8, x: f64, y: f64, z: f64) -> f64 {
        let h = hash & 15;
        let u = if h < 8 { x } else { y };
        let v = if h < 4 { y } else if h == 12 || h == 14 { x } else { z };
        (if (h & 1) == 0 { u } else { -u }) + (if (h & 2) == 0 { v } else { -v })
    }

    pub fn noise(&self, mut x: f64, mut y: f64, mut z: f64) -> f64 {
        let x_floor = x.floor();
        let y_floor = y.floor();
        let z_floor = z.floor();

        let xi = (x_floor as i32) & 255;
        let yi = (y_floor as i32) & 255;
        let zi = (z_floor as i32) & 255;

        x -= x_floor;
        y -= y_floor;
        z -= z_floor;

        let u = self.fade(x);
        let v = self.fade(y);
        let w = self.fade(z);

        let a = self.perm[xi as usize] as usize + yi as usize;
        let aa = self.perm[a & 511] as usize + zi as usize;
        let ab = self.perm[(a + 1) & 511] as usize + zi as usize;
        let b = self.perm[(xi + 1) as usize] as usize + yi as usize;
        let ba = self.perm[b & 511] as usize + zi as usize;
        let bb = self.perm[(b + 1) & 511] as usize + zi as usize;

        self.lerp(w,
            self.lerp(v,
                self.lerp(u, self.grad(self.perm[aa & 511], x, y, z),
                             self.grad(self.perm[ba & 511], x - 1.0, y, z)),
                self.lerp(u, self.grad(self.perm[ab & 511], x, y - 1.0, z),
                             self.grad(self.perm[bb & 511], x - 1.0, y - 1.0, z))),
            self.lerp(v,
                self.lerp(u, self.grad(self.perm[(aa + 1) & 511], x, y, z - 1.0),
                             self.grad(self.perm[(ba + 1) & 511], x - 1.0, y, z - 1.0)),
                self.lerp(u, self.grad(self.perm[(ab + 1) & 511], x, y - 1.0, z - 1.0),
                             self.grad(self.perm[(bb + 1) & 511], x - 1.0, y - 1.0, z - 1.0)))
        )
    }
}

// ============ Jacobi Eigenvalue Solver ============

pub fn solve_eigen_system(a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ];
    let mut d = [
        [a[0][0], a[0][1], a[0][2]],
        [a[1][0], a[1][1], a[1][2]],
        [a[2][0], a[2][1], a[2][2]]
    ];

    let max_iterations = 50;
    let eps = 1e-6;

    for _ in 0..max_iterations {
        let mut max_val = 0.0;
        let mut p = 0;
        let mut q = 1;
        for i in 0..3 {
            for j in (i + 1)..3 {
                if d[i][j].abs() > max_val {
                    max_val = d[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }

        if max_val < eps {
            break;
        }

        let diff = d[q][q] - d[p][p];
        let mut t;
        if d[p][q].abs() < diff.abs() * 1e-10 {
            t = d[p][q] / diff;
        } else {
            let phi = diff / (2.0 * d[p][q]);
            t = 1.0 / (phi.abs() + (1.0 + phi * phi).sqrt());
            if phi < 0.0 {
                t = -t;
            }
        }

        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let tau = s / (1.0 + c);

        let temp = d[p][q];
        d[p][q] = 0.0;
        d[p][p] -= t * temp;
        d[q][q] += t * temp;

        for i in 0..p {
            let g = d[i][p];
            let h = d[i][q];
            d[i][p] = g - s * (h + g * tau);
            d[i][q] = h + s * (g - h * tau);
        }
        for i in (p + 1)..q {
            let g = d[p][i];
            let h = d[i][q];
            d[p][i] = g - s * (h + g * tau);
            d[i][q] = h + s * (g - h * tau);
        }
        for i in (q + 1)..3 {
            let g = d[p][i];
            let h = d[q][i];
            d[p][i] = g - s * (h + g * tau);
            d[q][i] = h + s * (g - h * tau);
        }

        for i in 0..3 {
            let g = v[i][p];
            let h = v[i][q];
            v[i][p] = g - s * (h + g * tau);
            v[i][q] = h + s * (g - h * tau);
        }
    }

    (
        [d[0][0], d[1][1], d[2][2]],
        v
    )
}

// ============ Connected Components BFS ============

pub fn find_connected_components(
    voxel_grid: &[u8],
    size: i32,
    height: i32,
) -> (Vec<i32>, i32, Vec<bool>) {
    let total_voxels = (size * height * size) as usize;
    let mut component_labels = vec![0; total_voxels];
    let mut current_label = 0;
    let mut touches_boundary = vec![false; 1];

    let q_size = 131072;
    let q_mask = q_size - 1;
    let mut queue_x = vec![0; q_size];
    let mut queue_y = vec![0; q_size];
    let mut queue_z = vec![0; q_size];
    for x in 0..size {
        for y in 0..height {
            for z in 0..size {
                let i = (x * height * size + y * size + z) as usize;
                if voxel_grid[i] == 1 && component_labels[i] == 0 {
                    current_label += 1;
                    touches_boundary.push(false);
                    
                    let mut head = 0;
                    let mut tail = 0;

                    queue_x[tail & q_mask] = x;
                    queue_y[tail & q_mask] = y;
                    queue_z[tail & q_mask] = z;
                    tail += 1;

                    component_labels[i] = current_label;

                    while head < tail {
                        let cx = queue_x[head & q_mask];
                        let cy = queue_y[head & q_mask];
                        let cz = queue_z[head & q_mask];
                        head += 1;

                        if cx == 0 || cx == size - 1 || cy == 0 || cy == height - 1 || cz == 0 || cz == size - 1 {
                            touches_boundary[current_label as usize] = true;
                        }

                        let neighbors = [
                            (cx + 1, cy, cz), (cx - 1, cy, cz),
                            (cx, cy + 1, cz), (cx, cy - 1, cz),
                            (cx, cy, cz + 1), (cx, cy, cz - 1)
                        ];

                        for &(nx, ny, nz) in &neighbors {
                            if nx >= 0 && nx < size && ny >= 0 && ny < height && nz >= 0 && nz < size {
                                let ni = (nx * height * size + ny * size + nz) as usize;
                                if voxel_grid[ni] == 1 && component_labels[ni] == 0 {
                                    component_labels[ni] = current_label;
                                    
                                    queue_x[tail & q_mask] = nx;
                                    queue_y[tail & q_mask] = ny;
                                    queue_z[tail & q_mask] = nz;
                                    tail += 1;

                                    if tail - head >= q_size {
                                        head += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    (component_labels, current_label, touches_boundary)
}

// ============ Poisson Disk Sampling ============

pub fn poisson_disk_sample(
    voxel_grid: &[u8],
    component_labels: &[i32],
    size: i32,
    height: i32,
    r: f64
) -> Vec<(f64, f64, f64)> {
    let mut component_seeds = HashMap::new();

    for x in 0..size {
        for y in 0..height {
            for z in 0..size {
                let i = (x * height * size + y * size + z) as usize;
                let label = component_labels[i];
                if voxel_grid[i] == 1 && label > 0 {
                    component_seeds.entry(label).or_insert((x as f64, y as f64, z as f64));
                }
            }
        }
    }

    let seed_points_list: Vec<&(f64, f64, f64)> = component_seeds.values().collect();
    if seed_points_list.is_empty() {
        return Vec::new();
    }

    let cell_size = r / 3.0f64.sqrt();
    let grid_w = (size as f64 / cell_size).ceil() as i32;
    let grid_h = (height as f64 / cell_size).ceil() as i32;
    let grid_d = (size as f64 / cell_size).ceil() as i32;

    let mut grid = vec![-1i32; (grid_w * grid_h * grid_d) as usize];
    let grid_idx = |px: f64, py: f64, pz: f64| -> usize {
        let gx = (px / cell_size).floor() as i32;
        let gy = (py / cell_size).floor() as i32;
        let gz = (pz / cell_size).floor() as i32;
        let gx_c = gx.clamp(0, grid_w - 1);
        let gy_c = gy.clamp(0, grid_h - 1);
        let gz_c = gz.clamp(0, grid_d - 1);
        (gx_c * grid_h * grid_d + gy_c * grid_d + gz_c) as usize
    };

    let mut samples = Vec::new();
    let mut active_list = Vec::new();

    for &seed in &seed_points_list {
        samples.push(*seed);
        active_list.push(*seed);
        grid[grid_idx(seed.0, seed.1, seed.2)] = (samples.len() - 1) as i32;
    }

    let r2 = r * r;
    let k = 30;
    
    let mut rng_state = 123456789u64;
    let rand_f64 = |state: &mut u64| -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 33) as f64) / 8589934592.0f64
    };

    while !active_list.is_empty() {
        let active_idx = (rand_f64(&mut rng_state) * active_list.len() as f64).floor() as usize;
        let p = active_list[active_idx];
        let mut found = false;

        for _ in 0..k {
            let theta = rand_f64(&mut rng_state) * std::f64::consts::TAU;
            let phi = (rand_f64(&mut rng_state) * 2.0 - 1.0).acos();
            let dist = r + rand_f64(&mut rng_state) * r;
            
            let nx = p.0 + dist * phi.sin() * theta.cos();
            let ny = p.1 + dist * phi.sin() * theta.sin();
            let nz = p.2 + dist * phi.cos();

            let nxi = nx.floor() as i32;
            let nyi = ny.floor() as i32;
            let nzi = nz.floor() as i32;

            if nxi >= 0 && nxi < size && nyi >= 0 && nyi < height && nzi >= 0 && nzi < size {
                let ni = (nxi * height * size + nyi * size + nzi) as usize;
                if voxel_grid[ni] == 1 && component_labels[ni] > 0 {
                    let mut ok = true;
                    let gx = (nx / cell_size).floor() as i32;
                    let gy = (ny / cell_size).floor() as i32;
                    let gz = (nz / cell_size).floor() as i32;

                    'check: for dx in -1..=1 {
                        for dy in -1..=1 {
                            for dz in -1..=1 {
                                let n_gx = gx + dx;
                                let n_gy = gy + dy;
                                let n_gz = gz + dz;
                                if n_gx >= 0 && n_gx < grid_w && n_gy >= 0 && n_gy < grid_h && n_gz >= 0 && n_gz < grid_d {
                                    let s_idx = grid[(n_gx * grid_h * grid_d + n_gy * grid_d + n_gz) as usize];
                                    if s_idx != -1 {
                                        let os = samples[s_idx as usize];
                                        let dx_sq = nx - os.0;
                                        let dy_sq = ny - os.1;
                                        let dz_sq = nz - os.2;
                                        if dx_sq * dx_sq + dy_sq * dy_sq + dz_sq * dz_sq < r2 {
                                            ok = false;
                                            break 'check;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if ok {
                        let new_sample = (nx, ny, nz);
                        samples.push(new_sample);
                        active_list.push(new_sample);
                        grid[grid_idx(nx, ny, nz)] = (samples.len() - 1) as i32;
                        found = true;
                        break;
                    }
                }
            }
        }

        if !found {
            active_list.swap_remove(active_idx);
        }
    }

    samples
}

// ============ K-Means Clustering ============

pub fn run_k_means(
    samples: &[(f64, f64, f64)],
    component_labels: &[i32],
    size: i32,
    height: i32,
    points_per_ellipsoid: usize
) -> Vec<Ellipsoid> {
    if samples.is_empty() {
        return Vec::new();
    }

    let mut component_groups = HashMap::new();
    for &p in samples {
        let i = (p.0.floor() as i32 * height * size + p.1.floor() as i32 * size + p.2.floor() as i32) as usize;
        let label = component_labels[i];
        component_groups.entry(label).or_insert_with(Vec::new).push(p);
    }

    let mut final_clusters = Vec::new();
    let mut rng_state = 987654321u64;
    let rand_f64 = |state: &mut u64| -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 33) as f64) / 8589934592.0f64
    };

    for (&label, group_points) in &component_groups {
        if group_points.is_empty() {
            continue;
        }

        let num_clusters = std::cmp::max(1, (group_points.len() as f64 / points_per_ellipsoid as f64).ceil() as usize);
        let mut sub_centroids = Vec::new();
        let mut used_indices = std::collections::HashSet::new();

        while sub_centroids.len() < num_clusters {
            let rand_idx = (rand_f64(&mut rng_state) * group_points.len() as f64).floor() as usize;
            if !used_indices.contains(&rand_idx) {
                used_indices.insert(rand_idx);
                sub_centroids.push(group_points[rand_idx]);
            }
        }

        let mut sub_clusters = Vec::new();
        for i in 0..num_clusters {
            sub_clusters.push(Ellipsoid {
                is_complete: true,
                center: sub_centroids[i],
                points_indices: Vec::new(),
                component_label: label,
                covariance: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                axes: [1.5, 1.5, 1.5],
                rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            });
        }

        if group_points.len() > 1 && num_clusters > 1 {
            for _iter in 0..10 {
                for sc in &mut sub_clusters {
                    sc.points_indices.clear();
                }

                for (idx, &p) in group_points.iter().enumerate() {
                    let mut min_dist = std::f64::INFINITY;
                    let mut best_cluster = 0;
                    for i in 0..num_clusters {
                        let dx = p.0 - sub_clusters[i].center.0;
                        let dy = p.1 - sub_clusters[i].center.1;
                        let dz = p.2 - sub_clusters[i].center.2;
                        let dist = dx*dx + dy*dy + dz*dz;
                        if dist < min_dist {
                            min_dist = dist;
                            best_cluster = i;
                        }
                    }
                    sub_clusters[best_cluster].points_indices.push(idx);
                }

                for sc in &mut sub_clusters {
                    if !sc.points_indices.is_empty() {
                        let mut sum_x = 0.0;
                        let mut sum_y = 0.0;
                        let mut sum_z = 0.0;
                        for &idx in &sc.points_indices {
                            let p = group_points[idx];
                            sum_x += p.0;
                            sum_y += p.1;
                            sum_z += p.2;
                        }
                        let len = sc.points_indices.len() as f64;
                        sc.center = (sum_x / len, sum_y / len, sum_z / len);
                    }
                }
            }
        } else {
            for idx in 0..group_points.len() {
                sub_clusters[0].points_indices.push(idx);
            }
        }

        final_clusters.extend(sub_clusters);
    }

    final_clusters
}

// ============ GMM EM Optimization ============

pub fn optimize_ellipsoids(
    samples: &[(f64, f64, f64)],
    component_labels: &[i32],
    touches_boundary: &[bool],
    size: i32,
    height: i32,
    mut clusters: Vec<Ellipsoid>,
    opt_iterations: usize,
    poisson_r: f64
) -> Vec<Ellipsoid> {
    if samples.is_empty() || clusters.is_empty() {
        return Vec::new();
    }

    let mut points_by_component = HashMap::new();
    for &p in samples {
        let i = (p.0.floor() as i32 * height * size + p.1.floor() as i32 * size + p.2.floor() as i32) as usize;
        let label = component_labels[i];
        points_by_component.entry(label).or_insert_with(Vec::new).push(p);
    }

    for _iter in 0..opt_iterations {
        let mut clusters_by_component = HashMap::new();
        for c in clusters {
            clusters_by_component.entry(c.component_label).or_insert_with(Vec::new).push(c);
        }

        let active_labels: Vec<i32> = clusters_by_component.keys().copied().collect();
        let mut next_global_clusters = Vec::new();

        for label in active_labels {
            let comp_points = points_by_component.get(&label);
            let mut comp_clusters = match clusters_by_component.remove(&label) {
                Some(cc) => cc,
                None => continue,
            };
            
            if comp_points.is_none() || comp_clusters.is_empty() {
                next_global_clusters.extend(comp_clusters);
                continue;
            }
            let comp_points = comp_points.unwrap();

            // E-Step
            let mut responsibilities = vec![vec![0.0f64; comp_clusters.len()]; comp_points.len()];

            for i in 0..comp_points.len() {
                let p = comp_points[i];
                let mut sum_exp = 0.0;

                for k in 0..comp_clusters.len() {
                    let c = &comp_clusters[k];
                    let dx = p.0 - c.center.0;
                    let dy = p.1 - c.center.1;
                    let dz = p.2 - c.center.2;
                    let d_sq = dx*dx + dy*dy + dz*dz;

                    let weight = (-d_sq / 100.0).exp();
                    responsibilities[i][k] = weight;
                    sum_exp += weight;
                }

                if sum_exp > 0.0 {
                    for k in 0..comp_clusters.len() {
                        responsibilities[i][k] /= sum_exp;
                    }
                }
            }

            // M-Step
            let mut comp_weights = vec![0.0f64; comp_clusters.len()];

            for k in 0..comp_clusters.len() {
                let c = &mut comp_clusters[k];
                let mut total_weight = 0.0;
                let mut sum_x = 0.0;
                let mut sum_y = 0.0;
                let mut sum_z = 0.0;

                for i in 0..comp_points.len() {
                    let w = responsibilities[i][k];
                    if w <= 0.0 { continue; }
                    let p = comp_points[i];
                    sum_x += p.0 * w;
                    sum_y += p.1 * w;
                    sum_z += p.2 * w;
                    total_weight += w;
                }

                comp_weights[k] = total_weight;

                if total_weight > 0.1 {
                    c.center = (sum_x / total_weight, sum_y / total_weight, sum_z / total_weight);

                    let mut cov_xx = 0.0;
                    let mut cov_xy = 0.0;
                    let mut cov_xz = 0.0;
                    let mut cov_yy = 0.0;
                    let mut cov_yz = 0.0;
                    let mut cov_zz = 0.0;

                    for i in 0..comp_points.len() {
                        let w = responsibilities[i][k];
                        if w <= 0.0 { continue; }
                        let p = comp_points[i];
                        let dx = p.0 - c.center.0;
                        let dy = p.1 - c.center.1;
                        let dz = p.2 - c.center.2;

                        cov_xx += dx * dx * w;
                        cov_xy += dx * dy * w;
                        cov_xz += dx * dz * w;
                        cov_yy += dy * dy * w;
                        cov_yz += dy * dz * w;
                        cov_zz += dz * dz * w;
                    }

                    let mut cov = [
                        [cov_xx / total_weight, cov_xy / total_weight, cov_xz / total_weight],
                        [cov_xy / total_weight, cov_yy / total_weight, cov_yz / total_weight],
                        [cov_xz / total_weight, cov_yz / total_weight, cov_zz / total_weight]
                    ];

                    let reg = 0.5;
                    cov[0][0] += reg;
                    cov[1][1] += reg;
                    cov[2][2] += reg;

                    c.covariance = cov;

                    let (eigenvalues, rotation) = solve_eigen_system(cov);
                    c.axes = [
                        1.5f64.max(2.0 * eigenvalues[0].abs().sqrt()),
                        1.5f64.max(2.0 * eigenvalues[1].abs().sqrt()),
                        1.5f64.max(2.0 * eigenvalues[2].abs().sqrt()),
                    ];
                    c.rotation = rotation;
                    let comp_touches = touches_boundary.get(label as usize).copied().unwrap_or(false);
                    c.is_complete = !comp_touches;
                }
            }

            // Adaptive Splitting
            let mut next_comp_clusters = Vec::new();
            for k in 0..comp_clusters.len() {
                let c = comp_clusters[k].clone();
                let w = comp_weights[k];

                let mut max_idx = 0;
                let mut max_val = -std::f64::INFINITY;
                for j in 0..3 {
                    if c.axes[j] > max_val {
                        max_val = c.axes[j];
                        max_idx = j;
                    }
                }

                if c.axes[max_idx] > 2.5 * poisson_r && w > 8.0 {
                    let a_max = c.axes[max_idx];
                    let v1 = c.rotation;
                    let rx = v1[0][max_idx];
                    let ry = v1[1][max_idx];
                    let rz = v1[2][max_idx];

                    let c1_center = (
                        c.center.0 + 0.25 * a_max * rx,
                        c.center.1 + 0.25 * a_max * ry,
                        c.center.2 + 0.25 * a_max * rz
                    );
                    let c2_center = (
                        c.center.0 - 0.25 * a_max * rx,
                        c.center.1 - 0.25 * a_max * ry,
                        c.center.2 - 0.25 * a_max * rz
                    );

                    next_comp_clusters.push(Ellipsoid {
                        is_complete: c.is_complete,
                        center: c1_center,
                        points_indices: Vec::new(),
                        component_label: label,
                        covariance: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        axes: [a_max / 2.0, 1.5, 1.5],
                        rotation: c.rotation,
                    });

                    next_comp_clusters.push(Ellipsoid {
                        is_complete: c.is_complete,
                        center: c2_center,
                        points_indices: Vec::new(),
                        component_label: label,
                        covariance: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        axes: [a_max / 2.0, 1.5, 1.5],
                        rotation: c.rotation,
                    });
                } else {
                    next_comp_clusters.push(c);
                }
            }

            next_global_clusters.extend(next_comp_clusters);
        }

        clusters = next_global_clusters;
    }

    clusters
}

// ============ Laplace Streamline Pathfinder ============
fn trilinear_interpolation(
    x: f64,
    y: f64,
    z: f64,
    voxel_grid: &[u8],
    component_labels: &[i32],
    size: i32,
    height: i32
) -> f64 {
    if x < 0.0 || x >= (size - 1) as f64 || y < 0.0 || y >= (height - 1) as f64 || z < 0.0 || z >= (size - 1) as f64 {
        return 0.0;
    }
    let x0 = x.floor() as i32;
    let x1 = x0 + 1;
    let y0 = y.floor() as i32;
    let y1 = y0 + 1;
    let z0 = z.floor() as i32;
    let z1 = z0 + 1;

    let tx = x - x0 as f64;
    let ty = y - y0 as f64;
    let tz = z - z0 as f64;

    let get_val = |cx: i32, cy: i32, cz: i32| -> f64 {
        let i = (cx * height * size + cy * size + cz) as usize;
        if voxel_grid[i] == 1 && component_labels[i] > 0 {
            1.0
        } else {
            0.0
        }
    };

    let c000 = get_val(x0, y0, z0);
    let c100 = get_val(x1, y0, z0);
    let c010 = get_val(x0, y1, z0);
    let c110 = get_val(x1, y1, z0);
    let c001 = get_val(x0, y0, z1);
    let c101 = get_val(x1, y0, z1);
    let c011 = get_val(x0, y1, z1);
    let c111 = get_val(x1, y1, z1);

    let c00 = c000 * (1.0 - tx) + c100 * tx;
    let c01 = c001 * (1.0 - tx) + c101 * tx;
    let c10 = c010 * (1.0 - tx) + c110 * tx;
    let c11 = c011 * (1.0 - tx) + c111 * tx;

    let c0 = c00 * (1.0 - ty) + c10 * ty;
    let c1 = c01 * (1.0 - ty) + c11 * ty;

    c0 * (1.0 - tz) + c1 * tz
}

pub fn solve_laplace_path(
    start_pt: (f64, f64, f64),
    end_pt: (f64, f64, f64),
    _voxel_grid: &[u8],
    _component_labels: &[i32],
    size: i32,
    height: i32,
    ellipsoids: &[Ellipsoid],
) -> Option<Vec<(f64, f64, f64)>> {
    let scale_factor = 4;
    let sub_x = (size as f64 / scale_factor as f64).ceil() as i32;
    let sub_y = (height as f64 / scale_factor as f64).ceil() as i32;
    let sub_z = (size as f64 / scale_factor as f64).ceil() as i32;
    let total_voxels = (sub_x * sub_y * sub_z) as usize;

    let mut phi = vec![0.5f32; total_voxels];
    let mut sigma = vec![1.0f32; total_voxels];
    let mut is_fixed = vec![0u8; total_voxels];

    for z in 0..sub_z {
        for y in 0..sub_y {
            for x in 0..sub_x {
                let idx = (x + y * sub_x + z * sub_x * sub_y) as usize;
                
                let fx = x as f64 * scale_factor as f64 + 2.0;
                let fy = y as f64 * scale_factor as f64 + 2.0;
                let fz = z as f64 * scale_factor as f64 + 2.0;
                
                let mut sum_benefit = 0.0;
                for c in ellipsoids {
                    let dx = fx - c.center.0;
                    let dy = fy - c.center.1;
                    let dz = fz - c.center.2;
                    
                    let dist_sq = dx*dx + dy*dy + dz*dz;
                    if dist_sq > 900.0 {
                        continue;
                    }
                    
                    let v1 = c.rotation;
                    let lx = v1[0][0]*dx + v1[1][0]*dy + v1[2][0]*dz;
                    let ly = v1[0][1]*dx + v1[1][1]*dy + v1[2][1]*dz;
                    let lz = v1[0][2]*dx + v1[1][2]*dy + v1[2][2]*dz;
                    
                    let lam0 = (c.axes[0] / 2.0).powi(2);
                    let lam1 = (c.axes[1] / 2.0).powi(2);
                    let lam2 = (c.axes[2] / 2.0).powi(2);
                    
                    let dm_sq = (lx*lx)/lam0 + (ly*ly)/lam1 + (lz*lz)/lam2;
                    let b = 27.0 * (-0.5 * dm_sq).exp();
                    sum_benefit += b;
                }
                
                sigma[idx] = (1.0 + sum_benefit) as f32;
            }
        }
    }

    let sx = (start_pt.0 / scale_factor as f64).round() as i32;
    let sy = (start_pt.1 / scale_factor as f64).round() as i32;
    let sz = (start_pt.2 / scale_factor as f64).round() as i32;
    let sx_c = sx.clamp(1, sub_x - 2);
    let sy_c = sy.clamp(1, sub_y - 2);
    let sz_c = sz.clamp(1, sub_z - 2);

    let ex = (end_pt.0 / scale_factor as f64).round() as i32;
    let ey = (end_pt.1 / scale_factor as f64).round() as i32;
    let ez = (end_pt.2 / scale_factor as f64).round() as i32;
    let ex_c = ex.clamp(1, sub_x - 2);
    let ey_c = ey.clamp(1, sub_y - 2);
    let ez_c = ez.clamp(1, sub_z - 2);

    let start_idx = (sx_c + sy_c * sub_x + sz_c * sub_x * sub_y) as usize;
    let end_idx = (ex_c + ey_c * sub_x + ez_c * sub_x * sub_y) as usize;

    is_fixed[start_idx] = 1;
    phi[start_idx] = 1.0;

    is_fixed[end_idx] = 1;
    phi[end_idx] = 0.0;

    let iterations = 150;
    let omega = 1.75f32;

    for _ in 0..iterations {
        for z in 1..(sub_z - 1) {
            for y in 1..(sub_y - 1) {
                for x in 1..(sub_x - 1) {
                    let idx = (x + y * sub_x + z * sub_x * sub_y) as usize;
                    if is_fixed[idx] == 1 {
                        continue;
                    }

                    let idx_xp = idx + 1;
                    let idx_xm = idx - 1;
                    let idx_yp = idx + sub_x as usize;
                    let idx_ym = idx - sub_x as usize;
                    let idx_zp = idx + (sub_x * sub_y) as usize;
                    let idx_zm = idx - (sub_x * sub_y) as usize;

                    let s_xp = 0.5 * (sigma[idx] + sigma[idx_xp]);
                    let s_xm = 0.5 * (sigma[idx] + sigma[idx_xm]);
                    let s_yp = 0.5 * (sigma[idx] + sigma[idx_yp]);
                    let s_ym = 0.5 * (sigma[idx] + sigma[idx_ym]);
                    let s_zp = 0.5 * (sigma[idx] + sigma[idx_zp]);
                    let s_zm = 0.5 * (sigma[idx] + sigma[idx_zm]);

                    let sum_s = s_xp + s_xm + s_yp + s_ym + s_zp + s_zm;
                    if sum_s > 1e-5 {
                        let target_val = (s_xp * phi[idx_xp] + s_xm * phi[idx_xm] + 
                                           s_yp * phi[idx_yp] + s_ym * phi[idx_ym] + 
                                           s_zp * phi[idx_zp] + s_zm * phi[idx_zm]) / sum_s;
                        phi[idx] += omega * (target_val - phi[idx]);
                    }
                }
            }
        }
    }

    let get_phi_and_gradient = |px: f64, py: f64, pz: f64| -> (f64, (f64, f64, f64)) {
        let gx = px / scale_factor as f64;
        let gy = py / scale_factor as f64;
        let gz = pz / scale_factor as f64;

        let x0 = gx.floor() as i32;
        let y0 = gy.floor() as i32;
        let z0 = gz.floor() as i32;

        let x0_c = x0.clamp(0, sub_x - 2);
        let y0_c = y0.clamp(0, sub_y - 2);
        let z0_c = z0.clamp(0, sub_z - 2);

        let x1_c = x0_c + 1;
        let y1_c = y0_c + 1;
        let z1_c = z0_c + 1;

        let tx = gx - x0 as f64;
        let ty = gy - y0 as f64;
        let tz = gz - z0 as f64;

        let c000 = phi[(x0_c + y0_c * sub_x + z0_c * sub_x * sub_y) as usize] as f64;
        let c100 = phi[(x1_c + y0_c * sub_x + z0_c * sub_x * sub_y) as usize] as f64;
        let c010 = phi[(x0_c + y1_c * sub_x + z0_c * sub_x * sub_y) as usize] as f64;
        let c110 = phi[(x1_c + y1_c * sub_x + z0_c * sub_x * sub_y) as usize] as f64;
        let c001 = phi[(x0_c + y0_c * sub_x + z1_c * sub_x * sub_y) as usize] as f64;
        let c101 = phi[(x1_c + y0_c * sub_x + z1_c * sub_x * sub_y) as usize] as f64;
        let c011 = phi[(x0_c + y1_c * sub_x + z1_c * sub_x * sub_y) as usize] as f64;
        let c111 = phi[(x1_c + y1_c * sub_x + z1_c * sub_x * sub_y) as usize] as f64;

        let c00 = c000 * (1.0 - tx) + c100 * tx;
        let c10 = c010 * (1.0 - tx) + c110 * tx;
        let c01 = c001 * (1.0 - tx) + c101 * tx;
        let c11 = c011 * (1.0 - tx) + c111 * tx;

        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;

        let val = c0 * (1.0 - tz) + c1 * tz;

        // X direction gradient (difference along X, interpolated over Y and Z)
        let dc_dtx_00 = c100 - c000;
        let dc_dtx_10 = c110 - c010;
        let dc_dtx_01 = c101 - c001;
        let dc_dtx_11 = c111 - c011;
        let dc_dtx_0 = dc_dtx_00 * (1.0 - ty) + dc_dtx_10 * ty;
        let dc_dtx_1 = dc_dtx_01 * (1.0 - ty) + dc_dtx_11 * ty;
        let grad_x = (dc_dtx_0 * (1.0 - tz) + dc_dtx_1 * tz) / scale_factor as f64;

        // Y direction gradient (difference along Y, interpolated over X and Z)
        let dc_dty_00 = c010 - c000;
        let dc_dty_10 = c110 - c100;
        let dc_dty_01 = c011 - c001;
        let dc_dty_11 = c111 - c101;
        let dc_dty_0 = dc_dty_00 * (1.0 - tx) + dc_dty_10 * tx;
        let dc_dty_1 = dc_dty_01 * (1.0 - tx) + dc_dty_11 * tx;
        let grad_y = (dc_dty_0 * (1.0 - tz) + dc_dty_1 * tz) / scale_factor as f64;

        // Z direction gradient (difference along Z, interpolated over X and Y)
        let dc_dtz_00 = c001 - c000;
        let dc_dtz_10 = c101 - c100;
        let dc_dtz_01 = c011 - c010;
        let dc_dtz_11 = c111 - c110;
        let dc_dtz_0 = dc_dtz_00 * (1.0 - tx) + dc_dtz_10 * tx;
        let dc_dtz_1 = dc_dtz_01 * (1.0 - tx) + dc_dtz_11 * tx;
        let grad_z = (dc_dtz_0 * (1.0 - ty) + dc_dtz_1 * ty) / scale_factor as f64;

        (val, (grad_x, grad_y, grad_z))
    };

    let mut path = vec![start_pt];
    let mut curr = start_pt;
    let step_size = 0.8;
    let max_path_steps = 600;

    for _ in 0..max_path_steps {
        let (_, (gx, gy, gz)) = get_phi_and_gradient(curr.0, curr.1, curr.2);

        let len = (gx * gx + gy * gy + gz * gz).sqrt();
        if len < 1e-8 {
            break;
        }

        curr.0 -= (gx / len) * step_size;
        curr.1 -= (gy / len) * step_size;
        curr.2 -= (gz / len) * step_size;

        path.push(curr);

        let dist_to_end = ((curr.0 - end_pt.0).powi(2) + (curr.1 - end_pt.1).powi(2) + (curr.2 - end_pt.2).powi(2)).sqrt();
        if dist_to_end < 3.0 {
            path.push(end_pt);
            break;
        }
    }

    Some(path)
}

/// 读取椭球数据并生成 Minecraft 粒子命令
pub fn ellipsoid_to_particles(json_path: &str, chunk_x: i32, chunk_y: i32) -> Vec<String> {
    // 1. 读取 JSON
    let data = fs::read_to_string(json_path).unwrap();
    let ellipsoids: Vec<Ellipsoid> = serde_json::from_str(&data).unwrap();

    let commands = Vec::new();
    let ox = chunk_x as f64 * 16.0;
    let oy = chunk_y as f64 * 384.0;

    // 2. 每个椭球生成粒子
    for e in ellipsoids {
        let cx = ox + e.center.0;
        let cy = oy + e.center.1;
        let cz = ox + e.center.2;  // Z 方向用 X 的偏移

        // 椭球表面均匀采样
        let n = 200; // 每个椭球200个粒子
        for _ in 0..n {
            // 球面上的均匀分布
            let theta = rand::random::<f64>() * std::f64::consts::PI * 2.0;
            let phi = rand::random::<f64>() * std::f64::consts::PI;

            // 单位球坐标
            let sx = phi.sin() * theta.cos();
            let sy = phi.sin() * theta.sin();
            let sz = phi.cos();

            // 缩放到椭球
            let px = cx + sx * e.axes[0];
            let py = cy + sy * e.axes[1];
            let pz = cz + sz * e.axes[2];

            summon_invisible_glow_block((px,py,pz));
        }
    }

    commands
}
