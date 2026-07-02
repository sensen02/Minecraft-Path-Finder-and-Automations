use std::collections::BinaryHeap;
use std::cmp::Ordering;
use std::sync::{LazyLock, Mutex};
use super::utils::{
    f2i, is_air, get_block_name, is_breakable, is_safe, get_overall_efficiency,
    HARDNESS, VISITED_CACHE, BEST_FATHER, BLOCK_CACHE, PATH_CACHE,
    HEALTH, is_debug, euclidean_dist
};
use super::chat::{CONFIG, Config};


const MAX_ASTAR_NODES: u32 = 200_000;

use super::laplace::{
    find_connected_components, poisson_disk_sample, run_k_means,
    optimize_ellipsoids, solve_laplace_path, get_block_from_cache, get_heightmap_from_cache,
    PRECOMPUTED_ELLIPSOIDS
};

// Neighbor relative offsets
const HORIZONTAL_NEIGHBORS: [(i32, i32, i32); 4] = [
    (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)
];
const VERTICAL_UP: (i32, i32, i32) = (0, 1, 0);
const VERTICAL_DOWN: (i32, i32, i32) = (0, -1, 0);
const VERTICAL_UP_DIAGNAL: [(i32, i32, i32); 4] = [
    (0, 1, 1), (1, 1, 0), (-1, 1, 0), (0, 1, -1)
];
const VERTICAL_FORWARD_DOWN: [(i32, i32, i32); 4] = [
    (0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 0, -1)
];
const HORIZONTAL_DIAGNAL: [(i32, i32, i32); 4] = [
    (1, 0, 1), (1, 0, -1), (-1, 0, -1), (-1, 0, 1)
];
const SORROUND_SPACE: [(i32, i32, i32); 10] = [
    (1, 0, 1), (1, 0, -1), (-1, 0, -1), (-1, 0, 1),
    (1, 1, 1), (1, 1, -1), (-1, 1, -1), (-1, 1, 1),
    (0, -1, 0), (0, 2, 0)
];

static is_laplace: LazyLock<Mutex<bool>> = LazyLock::new(|| Mutex::new(false));
static laplace_path: LazyLock<Mutex<Option<Vec<(f64, f64, f64)>>>> = LazyLock::new(|| Mutex::new(None));

static LAPLACE_PATH_CACHE: LazyLock<Mutex<Option<LaplacePathCache>>> = LazyLock::new(|| Mutex::new(None));

struct LaplacePathCache {
    segments: Vec<((f64, f64, f64), (f64, f64, f64))>,
    bounding_boxes: Vec<((f64, f64, f64), (f64, f64, f64))>, // 每个线段的包围盒
}

#[derive(Debug, Clone, PartialEq)]
struct AStarNode {
    pos: (i32, i32, i32),
    g: f64,
    f: f64,
    parent: Option<(i32, i32, i32)>,
}

impl Eq for AStarNode {}

impl Ord for AStarNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other.f.partial_cmp(&self.f).unwrap_or(Ordering::Equal)
    }
}

impl PartialOrd for AStarNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn cal_min_cost(current: (f64, f64, f64), goal: (f64, f64, f64), surface_y: f64) -> f64 {
    let (x1, y1, z1) = current;
    let (x2, y2, z2) = goal;
    let config = CONFIG.lock().unwrap();

    // 1. 完全在地面上
    if y1 >= surface_y && y2 >= surface_y {
        let dx = x1 - x2;
        let dy = y1 - y2;
        let dz = z1 - z2;
        return (dx * dx + dy * dy + dz * dz).sqrt() * config.cost_surface_move;
    }

    // 2. 完全在地下
    if y1 < surface_y && y2 < surface_y {
        let dx = (x1 - x2).abs();
        let dy = (y1 - y2).abs();
        let dz = (z1 - z2).abs();
        let cost_y = if y2 > y1 { config.cost_ug_up } else { config.cost_ug_down };
        return (dx + dz) * config.cost_ug_walk + dy * cost_y;
    }

    // 3. 跨越边界的情况 (一上一下)
    let (ug_y, _, surf_pt_y) = if y1 < surface_y {
        (y1, y2, y2)
    } else {
        (y2, y1, y1)
    };

    let dy_to_surface = (surface_y - ug_y).abs();
    let ug_part_cost = if y1 < surface_y {
        dy_to_surface * config.cost_ug_up
    } else {
        dy_to_surface * config.cost_ug_down
    };

    let dx = x1 - x2;
    let dz = z1 - z2;
    let dy_above_surface = (surf_pt_y - surface_y).abs(); 
    
    let surf_dist = (dx * dx + dz * dz + dy_above_surface * dy_above_surface).sqrt();
    let surf_part_cost = surf_dist * config.cost_surface_move;

    ug_part_cost + surf_part_cost
}

fn cal_cost_create_space(pos: (i32, i32, i32), config: &Config) -> f64 {
    let mut tot_cost = 0.0;
    let hardness_map = HARDNESS.lock().unwrap();

    for (x, y, z) in [(pos.0, pos.1, pos.2), (pos.0, pos.1 + 1, pos.2)] {
        if let Some(name) = get_block_name(x, y, z) {
            if !is_breakable(&name) {
                return -1.0;
            }
            if !is_safe(&name) {
                return -1.0;
            }
            if !is_air(x, y, z) {
                let hardness = hardness_map.get(&name).copied().unwrap_or(1.0);
                let efficiency = get_overall_efficiency();
                tot_cost += hardness * config.break_cost / efficiency.max(0.1);
            }
        }
    }
    drop(hardness_map);

    if is_air(pos.0, pos.1 - 1, pos.2) {
        tot_cost += config.place_block_cost;
    }

    for inc in SORROUND_SPACE {
        let cp = (pos.0 + inc.0, pos.1 + inc.1, pos.2 + inc.2);
        if let Some(name) = get_block_name(cp.0, cp.1, cp.2) {
            if !is_safe(&name) {
                return -1.0;
            }
        }
    }

    tot_cost
}

fn get_single_block_break_cost(pos: (i32, i32, i32), config: &Config) -> f64 {
    let hardness_map = HARDNESS.lock().unwrap();
    if let Some(name) = get_block_name(pos.0, pos.1, pos.2) {
        if is_air(pos.0, pos.1, pos.2) {
            return 0.0;
        }
        if !is_breakable(&name) {
            return -1.0;
        }
        if !is_safe(&name) {
            return -1.0;
        }
        for nxt in HORIZONTAL_NEIGHBORS.iter().chain([&VERTICAL_UP, &VERTICAL_DOWN]) {
            let ap = (pos.0 + nxt.0, pos.1 + nxt.1, pos.2 + nxt.2);
            if let Some(nname) = get_block_name(ap.0, ap.1, ap.2) {
                if !is_safe(&nname) {
                    return -1.0;
                }
            }
        }

        let hardness = hardness_map.get(&name).copied().unwrap_or(1.0);
        let efficiency = get_overall_efficiency();
        return hardness * config.break_cost / efficiency.max(0.1);
    }
    0.0
}

fn dfs_sync(start: (f64, f64, f64), target: (i32, i32, i32), max_dist: f64) {
    let st = start;
    let ed = (target.0 as f64, target.1 as f64, target.2 as f64);
    let mut stack = vec![start];

    while let Some(crp) = stack.pop() {
        let dist = ((crp.0 - st.0).powi(2) + (crp.1 - st.1).powi(2) + (crp.2 - st.2).powi(2)).sqrt()
            + ((crp.0 - ed.0).powi(2) + (crp.1 - ed.1).powi(2) + (crp.2 - ed.2).powi(2)).sqrt();
        if dist > max_dist {
            continue;
        }

        let pos_i = (f2i(crp.0), f2i(crp.1), f2i(crp.2));
        let mut cache = BLOCK_CACHE.lock().unwrap();
        if cache.contains_key(&pos_i) {
            continue;
        }
        cache.insert(pos_i, crate::get_block(pos_i.0, pos_i.1, pos_i.2));
        drop(cache);

        stack.extend_from_slice(&[
            (crp.0 + 1.0, crp.1, crp.2),
            (crp.0 - 1.0, crp.1, crp.2),
            (crp.0, crp.1 + 1.0, crp.2),
            (crp.0, crp.1 - 1.0, crp.2),
            (crp.0, crp.1, crp.2 + 1.0),
            (crp.0, crp.1, crp.2 - 1.0),
        ]);
    }
}

fn is_in_laplace_cylinder(pos: (i32, i32, i32)) -> bool {
    let radius = CONFIG.lock().unwrap().LAPLACE_PATH_RADIUS;
    
    // 如果 Laplace 路径缓存可用，使用缓存加速
    if let Some(cache) = LAPLACE_PATH_CACHE.lock().unwrap().as_ref() {
        let pos_f = (pos.0 as f64, pos.1 as f64, pos.2 as f64);
        return cache.contains_point(pos_f, radius);
    }

    // 回退到常规计算
    let path_guard = laplace_path.lock().unwrap();
    let path = match path_guard.as_ref() {
        Some(p) => p,
        None => return false,
    };

    if path.len() < 2 {
        return false;
    }

    let pos_f = (pos.0 as f64, pos.1 as f64, pos.2 as f64);

    // 检查到路径上所有线段的最短距离
    for i in 0..path.len() - 1 {
        let p1 = path[i];
        let p2 = path[i + 1];

        // 计算点到线段的最短距离
        let dist = point_to_segment_distance(pos_f, p1, p2);

        if dist <= radius {
            return true;
        }
    }
    false
}

fn point_to_segment_distance(p: (f64, f64, f64), a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
    let (px, py, pz) = p;
    let (ax, ay, az) = a;
    let (bx, by, bz) = b;

    // 向量 AB 和 AP
    let abx = bx - ax;
    let aby = by - ay;
    let abz = bz - az;
    let apx = px - ax;
    let apy = py - ay;
    let apz = pz - az;

    // 计算投影参数 t
    let ab_len_sq = abx*abx + aby*aby + abz*abz;
    if ab_len_sq < 1e-10 {
        // 线段退化为点
        return ((px - ax).powi(2) + (py - ay).powi(2) + (pz - az).powi(2)).sqrt();
    }

    let t = (apx*abx + apy*aby + apz*abz) / ab_len_sq;
    let t_clamped = t.clamp(0.0, 1.0);

    // 最近点坐标
    let cx = ax + t_clamped * abx;
    let cy = ay + t_clamped * aby;
    let cz = az + t_clamped * abz;

    // 距离
    ((px - cx).powi(2) + (py - cy).powi(2) + (pz - cz).powi(2)).sqrt()
}

impl LaplacePathCache {
    fn new(path: &[(f64, f64, f64)], radius: f64) -> Self {
        let mut segments = Vec::new();
        let mut bounding_boxes = Vec::new();

        for i in 0..path.len() - 1 {
            let p1 = path[i];
            let p2 = path[i + 1];
            segments.push((p1, p2));

            // 计算线段包围盒
            let min_x = p1.0.min(p2.0) - radius;
            let max_x = p1.0.max(p2.0) + radius;
            let min_y = p1.1.min(p2.1) - radius;
            let max_y = p1.1.max(p2.1) + radius;
            let min_z = p1.2.min(p2.2) - radius;
            let max_z = p1.2.max(p2.2) + radius;

            bounding_boxes.push(((min_x, min_y, min_z), (max_x, max_y, max_z)));
        }

        Self { segments, bounding_boxes }
    }

    /// 快速判断点是否在路径柱体内（先用包围盒过滤）
    fn contains_point(&self, pos: (f64, f64, f64), radius: f64) -> bool {
        let (px, py, pz) = pos;

        // 先用包围盒粗筛
        for i in 0..self.segments.len() {
            let ((min_x, min_y, min_z), (max_x, max_y, max_z)) = self.bounding_boxes[i];

            if px < min_x || px > max_x || py < min_y || py > max_y || pz < min_z || pz > max_z {
                continue;
            }

            // 精确计算点到线段距离
            let (p1, p2) = self.segments[i];
            let dist = point_to_segment_distance(pos, p1, p2);

            if dist <= radius {
                return true;
            }
        }

        false
    }
}


/// 在路径更新时调用此函数重建缓存
fn rebuild_laplace_cache() {
    let path_guard = laplace_path.lock().unwrap();
    if let Some(path) = path_guard.as_ref() {
        if path.len() >= 2 {
            let radius = CONFIG.lock().unwrap().LAPLACE_PATH_RADIUS;
            let cache = LaplacePathCache::new(path, radius);
            *LAPLACE_PATH_CACHE.lock().unwrap() = Some(cache);
        } else {
            *LAPLACE_PATH_CACHE.lock().unwrap() = None;
        }
    }
}


//继承了椭球内部空间剪纸和沿着laplace path的剪枝
fn heuristic(a: (i32, i32, i32), b: (i32, i32, i32), start: (i32, i32, i32)) -> f64 {
    let dist_start_to_current = euclidean_dist(start, a);
    let dist_current_to_goal = euclidean_dist(a, b);
    let dist_start_to_goal = euclidean_dist(start, b);

    if !*is_laplace.lock().unwrap() && dist_start_to_goal > 0.0 && dist_start_to_current + dist_current_to_goal >= 3.0 * dist_start_to_goal {
        return f64::INFINITY;
    }else if *is_laplace.lock().unwrap() {
        if is_in_laplace_cylinder(a) {
            let dx = (a.0 - b.0).abs() as f64;
            let dy = (a.1 - b.1).abs() as f64;
            let dz = (a.2 - b.2).abs() as f64;
            return dx.max(dy).max(dz); // Chebyshev 距离，适合你的移动模式
        }
    }

    let dx = (a.0 - b.0).abs() as f64;
    let dy = (a.1 - b.1).abs() as f64;
    let dz = (a.2 - b.2).abs() as f64;
    dx.max(dy).max(dz)
}

fn A_star(start: (f64, f64, f64), goal: (i32, i32, i32)) -> Option<Vec<(f64, f64, f64)>> {
    let start_i = (f2i(start.0), f2i(start.1), f2i(start.2));
    let goal_i = goal;
    let config = { CONFIG.lock().unwrap().clone() };

    let mut open_set = BinaryHeap::new();
    let mut nodes_expanded: u32 = 0;

    let h = heuristic(start_i, goal_i, start_i);
    open_set.push(AStarNode { pos: start_i, g: 0.0, f: h, parent: None });
    VISITED_CACHE.lock().unwrap().insert(start_i, 0.0);

    while let Some(current) = open_set.pop() {
        nodes_expanded += 1;
        if nodes_expanded > MAX_ASTAR_NODES {
            println!("[DEBUG] A* exceeded node limit ({MAX_ASTAR_NODES}), aborting");
            return None;
        }
        if current.pos == goal_i {
            let mut path = Vec::new();
            let mut pos = goal_i;
            path.push((pos.0 as f64, pos.1 as f64, pos.2 as f64));
            let father = BEST_FATHER.lock().unwrap();
            while let Some(&parent) = father.get(&pos) {
                pos = parent;
                path.push((pos.0 as f64, pos.1 as f64, pos.2 as f64));
            }
            path.reverse();
            return Some(path);
        }

        {
            let visited = VISITED_CACHE.lock().unwrap();
            if current.g > *visited.get(&current.pos).unwrap_or(&f64::INFINITY) {
                continue;
            }
        }

        for nxt in HORIZONTAL_NEIGHBORS.iter() {
            let nxp = (nxt.0+current.pos.0, nxt.1+current.pos.1, nxt.2+current.pos.2);
            let cost = cal_cost_create_space(nxp, &config);
            if cost < 0.0 { continue; }
            let ng = current.g + config.walk_cost + cost;
            {
                let mut visited = VISITED_CACHE.lock().unwrap();
                let mut father = BEST_FATHER.lock().unwrap();
                if ng < *visited.get(&nxp).unwrap_or(&f64::INFINITY) {
                    visited.insert(nxp, ng);
                    father.insert(nxp, current.pos);
                    let crh = heuristic(nxp, goal_i, start_i);
                    if crh.is_finite() {
                        open_set.push(AStarNode{pos: nxp, g: ng, f: ng + crh, parent: Some(current.pos)});
                    }
                }
            }
        }

        for nxt in HORIZONTAL_DIAGNAL.iter() {
            let (dx, dy, dz) = *nxt;
            let nxp = (current.pos.0 + dx, current.pos.1 + dy, current.pos.2 + dz);

            let side1 = (current.pos.0 + dx, current.pos.1, current.pos.2);
            let side2 = (current.pos.0, current.pos.1, current.pos.2 + dz);

            let is_path_clear =
                is_air(nxp.0, nxp.1, nxp.2) && is_air(nxp.0, nxp.1 + 1, nxp.2) &&
                    is_air(side1.0, side1.1, side1.2) && is_air(side1.0, side1.1 + 1, side1.2) &&
                    is_air(side2.0, side2.1, side2.2) && is_air(side2.0, side2.1 + 1, side2.2);

            if !is_path_clear {
                continue;
            }

            if is_air(nxp.0, nxp.1 - 1, nxp.2) {
                continue;
            }

            let ng = current.g + config.walk_cost * 1.41;
            {
                let mut visited = VISITED_CACHE.lock().unwrap();
                let mut father = BEST_FATHER.lock().unwrap();
                if ng < *visited.get(&nxp).unwrap_or(&f64::INFINITY) {
                    visited.insert(nxp, ng);
                    father.insert(nxp, current.pos);
                    let crh = heuristic(nxp, goal_i, start_i);
                    if crh.is_finite() {
                        open_set.push(AStarNode { pos: nxp, g: ng, f: ng + crh, parent: Some(current.pos) });
                    }
                }
            }
        }
        for nxt in VERTICAL_UP_DIAGNAL.iter() {
            let (dx, dy, dz) = *nxt;
            let nxp = (current.pos.0 + dx, current.pos.1 + dy, current.pos.2 + dz);

            let mut totc: f64 = 0.0;

            let head_bonk_pos = (current.pos.0, current.pos.1 + 2, current.pos.2);
            let cost_head = get_single_block_break_cost(head_bonk_pos, &config);

            if cost_head < 0.0 { continue; }
            totc += cost_head;

            let cost_dest = cal_cost_create_space(nxp, &config);

            if cost_dest < 0.0 { continue; }
            totc += cost_dest;

            totc += config.jump_cost;
            totc += config.walk_cost;

            if is_air(nxp.0, nxp.1 - 1, nxp.2) {
                continue;
            }

            let ng = current.g + totc;
            {
                let mut visited = VISITED_CACHE.lock().unwrap();
                let mut father = BEST_FATHER.lock().unwrap();
                if ng < *visited.get(&nxp).unwrap_or(&f64::INFINITY) {
                    visited.insert(nxp, ng);
                    father.insert(nxp, current.pos);
                    let crh = heuristic(nxp, goal_i, start_i);
                    if crh.is_finite() {
                        open_set.push(AStarNode { pos: nxp, g: ng, f: ng + crh, parent: Some(current.pos) });
                    }
                }
            }
        }
        {
            let (dx, dy, dz) = VERTICAL_UP;
            let nxp = (current.pos.0 + dx, current.pos.1 + dy + 1, current.pos.2 + dz);
            let mut totc = get_single_block_break_cost(nxp, &config);
            if totc < 0.0 { continue; }
            totc += config.place_block_cost;
            totc += config.jump_cost;
            let ng = current.g + totc;
            {
                let mut visited = VISITED_CACHE.lock().unwrap();
                let mut father = BEST_FATHER.lock().unwrap();
                if ng < *visited.get(&nxp).unwrap_or(&f64::INFINITY) {
                    visited.insert(nxp, ng);
                    father.insert(nxp, current.pos);
                    let crh = heuristic(nxp, goal_i, start_i);
                    if crh.is_finite() {
                        open_set.push(AStarNode { pos: nxp, g: ng, f: ng + crh, parent: Some(current.pos) });
                    }
                }
            }
        }
        for nxt in VERTICAL_FORWARD_DOWN.iter() {
            let (dx, _dy, dz) = nxt;
            let mut fall_y = current.pos.1;
            let mut fall_dist: f64 = 0.0;
            while fall_y >= -64 && is_air(current.pos.0 + dx, fall_y, current.pos.2 + dz) {
                fall_y -= 1;
                fall_dist += 1.0;
                if fall_dist > *HEALTH.lock().unwrap() {
                    break;
                }
            }

            let landing_y = fall_y + 1;
            if landing_y >= current.pos.1 {
                continue;
            }

            if !is_air(current.pos.0 + dx, current.pos.1 + 1, current.pos.2 + dz) {
                continue;
            }

            let mut is_path_safe = true;
            for y in fall_y..=(current.pos.1 + 1) {
                if let Some(name) = get_block_name(current.pos.0 + dx, y, current.pos.2 + dz) {
                    if !is_safe(&name) {
                        is_path_safe = false;
                        break;
                    }
                }
            }
            if !is_path_safe {
                continue;
            }

            let nxp = (current.pos.0 + dx, landing_y, current.pos.2 + dz);
            let drop_height = (current.pos.1 - landing_y) as f64;
            let totc = (drop_height - 3.0).max(0.0) * config.cost_damage + config.walk_cost;
            let ng = current.g + totc;
            {
                let mut visited = VISITED_CACHE.lock().unwrap();
                let mut father = BEST_FATHER.lock().unwrap();
                if ng < *visited.get(&nxp).unwrap_or(&f64::INFINITY) {
                    visited.insert(nxp, ng);
                    father.insert(nxp, current.pos);
                    let crh = heuristic(nxp, goal_i, start_i);
                    if crh.is_finite() {
                        open_set.push(AStarNode { pos: nxp, g: ng, f: ng + crh, parent: Some(current.pos) });
                    }
                }
            }
        }
    }

    None
}

pub fn summon_invisible_glow_block(vec: (f64, f64, f64)) {
    
    let command = format!(
        r#"/summon falling_block {} {} {} {{BlockState:{{Name:"minecraft:sand"}}, Time:-2147483648, NoGravity:1b, Glowing:1b, ActiveEffects:[{{Id:14,Amplifier:0,Duration:999999,ShowParticles:0b}}]}}"#,
        vec.0, vec.1, vec.2
    );
    
    crate::send_chat(&command);
}

fn show_path(path: &[(f64, f64, f64)]) {
    for p in path {
        summon_invisible_glow_block((p.0, p.1, p.2));
    }
}

pub fn compute_path(start: (f64, f64, f64), goal: (i32, i32, i32)) -> bool {
    //在距离较近时,使用Astar,在较远时,使用laplace全局规划
    let dist = (goal.0-start.0 as i32).abs() + (goal.1-start.1 as i32).abs() + (goal.2 - start.2 as i32).abs();
    if dist > 40 {
        compute_laplace_path(start, goal);
        *is_laplace.lock().unwrap() = true;//使用laplace全局规划
    }else{
        *is_laplace.lock().unwrap()=false;//直接Astar
    }

    let path = A_star(start, goal);
    if let Some(path) = path {
        let mut cache = PATH_CACHE.lock().unwrap();
        cache.clear();
        for p in &path {
            cache.push_back(*p);
        }
        println!("[DEBUG] compute_path: {} waypoints", path.len());
        if *is_debug.lock().unwrap() {
            show_path(&path);
        }
        true
    } else {
        println!("[DEBUG] compute_path: No path found");
        false
    }
}

/// 拉普拉斯流线连续空间寻路函数:这是我用AI自创的寻路算法,效果未知,反正高大上就是了
///
/// 【核心数学/物理原理解析】：
/// 1. **局部包围盒体素化 (Local Voxelization)**:
///    以起点和终点为中心计算一个包围盒，将包围盒内的 Minecraft 方块属性（空气/实心）
///    映射为体素网络 `voxel_grid`，其中 1 代表空气/通道（Conductivity 高值区域），0 代表岩石/实心（阻隔区域）。
/// 2. **连通分量分析 (Connected Components)**:
///    利用三维 BFS 标记算法对局部体素网络进行连通区域分析，确保寻路仅在包含起点与终点的有效洞穴空间内进行。
/// 3. **泊松盘采样 (Poisson Disk Sampling)**:
///    在洞穴连通分量的空气体素内进行 Poisson-Disk 采样，获取分布均匀的特征中心点。
/// 4. **GMM 椭圆拟合 (Gaussian Mixture Model EM)**:
///    以泊松采样点为观测样本，使用 K-Means 初始化后，进行 Gaussian Mixture Model 的 EM (期望最大化) 优化。
///    通过协方差矩阵（Covariance Matrix）的特征分解（特征值与特征向量），拟合出与洞穴走势/轮廓完美契合的三维旋转椭圆簇。
/// 5. **拉普拉斯方程势场求解 (Laplace Equation & SOR Solver)**:
///    设定边界条件：起点势能为 \(\Phi = 1.0\)，终点势能为 \(\Phi = 0.0\)。
///    在导电率（Conductivity）场 \(\sigma\) 约束下求解偏微分方程：
///    \[ \nabla \cdot (\sigma \nabla \Phi) = 0 \]
///    其中椭圆内部拥有极高导电率，实心岩石导电率为极低基底。采用 SOR（Successive Over-Relaxation, 超松弛迭代法，取阻尼因子 \(\omega = 1.75\)）
///    求解出包围盒内部的连续电势场分量 \(\Phi(x, y, z)\)。
/// 6. **梯度流线跟踪 (Streamline Descent)**:
///    从起点开始，沿着电势场负梯度方向 \(-\nabla \Phi\) 执行三维连续梯度下降，如水流般自然平滑地流向终点（势能 0），
///    从而避开所有复杂的障碍物，得到一条绝对平滑、连续的流线寻路轨迹。

pub fn compute_laplace_path(start: (f64, f64, f64), goal: (i32, i32, i32)) -> bool {
    let start_x = start.0;
    let start_y = start.1;
    let start_z = start.2;
    let goal_x = goal.0 as f64;
    let goal_y = goal.1 as f64;
    let goal_z = goal.2 as f64;

    // 1. 根据起点与终点动态生成包围盒，并扩展 16 格的边界以确保场求解的边界条件不受扰动
    let min_x_f = start_x.min(goal_x) - 16.0;
    let max_x_f = start_x.max(goal_x) + 16.0;
    let min_y_f = start_y.min(goal_y) - 16.0;
    let max_y_f = start_y.max(goal_y) + 16.0;
    let min_z_f = start_z.min(goal_z) - 16.0;
    let max_z_f = start_z.max(goal_z) + 16.0;

    let min_x = min_x_f.floor() as i32;
    let min_y = min_y_f.floor() as i32;
    let min_z = min_z_f.floor() as i32;

    let size_x = (max_x_f - min_x_f).ceil() as i32;
    let size_y = (max_y_f - min_y_f).ceil() as i32;
    let size_z = (max_z_f - min_z_f).ceil() as i32;

    // 将水平维度统一以适应 laplace 解算器所期望的对称网格大小，限制大小避免严重卡顿
    let size = size_x.max(size_z).clamp(32, 128);
    let height = size_y.clamp(32, 128);

    // 2. 将 Minecraft 地图方块数据提取为本地一维体素网络数组 (1 = Air, 0 = Stone)
    // 2. 将 Minecraft 地图方块数据提取为本地一维体素网络数组 (1 = Air, 0 = Stone)
    // 从全局区块缓存高速获取地面高度与体素阻挡，避免高频方块查询造成的网络/Tick卡顿
    let mut voxel_grid = vec![0u8; (size * height * size) as usize];
    for x in 0..size {
        for z in 0..size {
            let wx = min_x + x;
            let wz = min_z + z;

            // 高速读取地面高度图
            let surface_y = get_heightmap_from_cache(wx, wz);

            for y in 0..height {
                let wy = min_y + y;
                let idx = (x * height * size + y * size + z) as usize;
                
                // 从全局区块缓存读取体素属性 (0 = Air, 1 = Solid)
                if get_block_from_cache(wx, wy, wz) == 0 && wy <= surface_y + 10 {
                    voxel_grid[idx] = 1;
                }
            }
        }
    }

    // 3. 计算相对本地包围盒起点的局部坐标，并做安全钳制防越界
    let local_start = (
        (start_x - min_x as f64).clamp(0.0, (size - 1) as f64),
        (start_y - min_y as f64).clamp(0.0, (height - 1) as f64),
        (start_z - min_z as f64).clamp(0.0, (size - 1) as f64)
    );
    let local_goal = (
        (goal_x - min_x as f64).clamp(0.0, (size - 1) as f64),
        (goal_y - min_y as f64).clamp(0.0, (height - 1) as f64),
        (goal_z - min_z as f64).clamp(0.0, (size - 1) as f64)
    );

    // 4. 连通性分析：找出局部的三维连通空洞结构，并获取连通块是否触碰包围盒边界的标志数组
    let (component_labels, num_components, touches_boundary) = find_connected_components(&voxel_grid, size, height);
    if num_components == 0 {
        println!("[DEBUG] compute_laplace_path: 局部包围盒内无连通空气结构");
        return false;
    }

    // 检测起点所在连通块是否触及边界
    let start_idx = (local_start.0.round() as i32 * height * size + local_start.1.round() as i32 * size + local_start.2.round() as i32) as usize;
    if let Some(&start_label) = component_labels.get(start_idx) {
        if start_label > 0 {
            let is_boundary_touching = touches_boundary.get(start_label as usize).copied().unwrap_or(false);
            if is_boundary_touching {
                println!("[DEBUG] compute_laplace_path: 起点连通块触碰边界，矿洞可能在视距外有延伸。");
            }
        }
    }

    // 5. 检查是否存在背景预计算的椭球缓存，以避免每次寻路都要运行耗时的 GMM EM 优化过程
    let precomputed = PRECOMPUTED_ELLIPSOIDS.lock().unwrap().clone();
    let optimized = if !precomputed.is_empty() {
        println!("[DEBUG] compute_laplace_path: 使用背景预计算缓存的 {} 个 GMM 椭球。", precomputed.len());
        let mut local_ellipsoids = Vec::new();
        for c in precomputed {
            let mut local_c = c.clone();
            local_c.center = (
                c.center.0 - min_x as f64,
                c.center.1 - min_y as f64,
                c.center.2 - min_z as f64,
            );
            local_ellipsoids.push(local_c);
        }
        local_ellipsoids
    } else {
        println!("[DEBUG] compute_laplace_path: 背景椭球缓存为空，在线实时执行 GMM EM 优化拟合...");
        // 泊松盘均匀采样：生成高斯混合模型所需的代表性坐标点簇
        let samples = poisson_disk_sample(&voxel_grid, &component_labels, size, height, 3.3);
        if samples.is_empty() {
            println!("[DEBUG] compute_laplace_path: 未能生成有效的泊松盘采样点");
            return false;
        }

        // KMeans 聚类初始化与 EM GMM 迭代优化，拟合出表征洞穴骨架的椭球参数簇
        let clusters = run_k_means(&samples, &component_labels, size, height, 5);
        if clusters.is_empty() {
            println!("[DEBUG] compute_laplace_path: KMeans 无法进行聚类分群");
            return false;
        }
        optimize_ellipsoids(&samples, &component_labels, &touches_boundary, size, height, clusters, 6, 3.3)
    };

    // 7. 解算拉普拉斯流线路径：执行 SOR 势场求解并沿势能梯度做流线追踪,并将path存入
    *laplace_path.lock().unwrap() = solve_laplace_path(local_start, local_goal, &voxel_grid, &component_labels, size, height, &optimized);

    // 8. 若成功追踪出连续流线轨迹，转换为世界坐标，填充全局寻路缓存
    if let Some(local_path) = &*laplace_path.lock().unwrap() {
        // 调试模式下生成高亮的发光沙子方块显示流线寻路轨迹与椭球范围
        if *is_debug.lock().unwrap() {
            let world_path: Vec<(f64, f64, f64)> = local_path.iter().map(|p| {
                (p.0 + min_x as f64, p.1 + min_y as f64, p.2 + min_z as f64)
            }).collect();
            show_path(&world_path);

            // 在世界坐标绘制椭球的外壳粒子，帮助排查势场引导问题
            for e in &optimized {
                let cx = min_x as f64 + e.center.0;
                let cy = min_y as f64 + e.center.1;
                let cz = min_z as f64 + e.center.2;

                let n = 120; // 每个椭球120个粒子
                for _ in 0..n {
                    let theta = rand::random::<f64>() * std::f64::consts::PI * 2.0;
                    let phi = rand::random::<f64>() * std::f64::consts::PI;

                    // 单位球坐标
                    let sx = phi.sin() * theta.cos();
                    let sy = phi.sin() * theta.sin();
                    let sz = phi.cos();

                    // 旋转椭球缩放
                    let v = e.rotation;
                    let rx = sx * e.axes[0];
                    let ry = sy * e.axes[1];
                    let rz = sz * e.axes[2];

                    // 转换回世界旋转空间
                    let px = cx + v[0][0]*rx + v[1][0]*ry + v[2][0]*rz;
                    let py = cy + v[0][1]*rx + v[1][1]*ry + v[2][1]*rz;
                    let pz = cz + v[0][2]*rx + v[1][2]*ry + v[2][2]*rz;

                    summon_invisible_glow_block((px, py, pz));
                }
            }
        }
        true
    } else {
        println!("[DEBUG] compute_laplace_path: 拉普拉斯梯度下降跟踪失败，未寻得可行流线");
        false
    }
}
