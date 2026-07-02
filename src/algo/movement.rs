use std::time::{Duration, Instant};
use std::sync::atomic::Ordering;
use azalea::BlockPos;

use crate::{walk_forward, jump, stop, send_chat, look_at, get_position};
use super::utils::{
    bot, is_air, get_block_name, is_breakable, is_safe,
    tot_block, check_change, cal_surface_height, parse_hardness,
    cal_overall_efficiency, swap_to_best_pickaxe, swap_to_usable_block,
    f2i, ActiveStep, StepKind, StepStatus, MovementTrend,
    IS_MINING, TARGET, IS_PAUSE, IS_TARGET_CHANGE, CUR_STEP, IS_EXECUTING,
    TRIED_TIMES, protection_time, is_init, is_debug, last_dist, CURRENT_TREND,
    TICK, PATH_CACHE, VISITED_CACHE, BEST_FATHER, PATH, reset_executing, SURFACE_HEIGHT
};
use super::pathfinding::compute_path;
use super::laplace::check_chunk_update;
use super::chat::CONFIG;

pub fn block_center(bx: i32, by: i32, bz: i32) -> (f64, f64, f64) {
    (bx as f64 + 0.5, by as f64, bz as f64 + 0.5)
}

pub fn mine_block(pos: (i32, i32, i32)) {
    let bot = bot();
    swap_to_best_pickaxe();
    look_at(pos.0 as f64 + 0.5, pos.1 as f64 + 0.5, pos.2 as f64 + 0.5);
    bot.start_mining(BlockPos::new(pos.0, pos.1, pos.2));
    *IS_MINING.lock().unwrap() = true;
}

pub fn place_block(x: i32, y: i32, z: i32) -> bool {
    send_chat("place block");
    let bot = bot();
    swap_to_usable_block();
    let below = BlockPos::new(x, y - 1, z);
    look_at(x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5);
    bot.block_interact(below);
    true
}

pub fn start_move_forward(target: (f64, f64, f64)) -> bool {
    let (tx, ty, tz) = target;
    let (bx, by, bz) = (f2i(tx), f2i(ty) - 1, f2i(tz));

    // 阻挡检测
    for y_off in 0..2 {
        let check_pos = (bx, by + 1 + y_off, bz);
        if !is_air(check_pos.0, check_pos.1, check_pos.2) {
            if let Some(name) = get_block_name(check_pos.0, check_pos.1, check_pos.2) {
                if !is_breakable(&name) || !is_safe(&name) {
                    return false;
                }
                mine_block(check_pos);
                return true;
            }
        }
    }

    // 悬空搭路
    if is_air(bx, by, bz) {
        if *tot_block.lock().unwrap() <= 0 {
            return false;
        }
        place_block(bx, by, bz);
    }
    send_chat("walk");

    look_at(tx, ty + 0.62, tz);
    walk_forward();
    true
}

pub fn start_move_diagonal(target: (f64, f64, f64)) -> bool {
    let pos = get_position();
    let side1 = (f2i(target.0), f2i(pos.1), f2i(pos.2));
    let side2 = (f2i(pos.0), f2i(pos.1), f2i(target.2));
    if !is_air(side1.0, side1.1, side1.2) || !is_air(side2.0, side2.1, side2.2) {
        return false;
    }
    send_chat("horizontal_diagonal");
    start_move_forward(target)
}

pub fn start_move_forward_up(target: (f64, f64, f64)) -> bool {
    let pos = get_position();
    let head_bonk = (f2i(pos.0), f2i(pos.1) + 1, f2i(pos.2));
    if !is_air(head_bonk.0, head_bonk.1, head_bonk.2) {
        return false;
    }
    look_at(target.0, target.1 + 1.62, target.2);
    walk_forward();
    jump();
    send_chat("forward_up");
    true
}

pub fn start_move_down(target: (f64, f64, f64)) -> bool {
    let pos = get_position();
    let fall_dist = pos.1 - target.1;
    if fall_dist > 3.0 {
        return false;
    }
    look_at(target.0, target.1 + 0.62, target.2);
    walk_forward();
    send_chat("down");
    true
}

pub fn start_move_up(target: (f64, f64, f64)) -> bool {
    let pos = get_position();
    if *tot_block.lock().unwrap() <= 0 {
        return false;
    }

    // 1. 挖掘头顶方块以腾出跳跃高度
    let head_pos = (f2i(pos.0), f2i(pos.1) + 2, f2i(pos.2));
    if !is_air(head_pos.0, head_pos.1, head_pos.2) {
        if let Some(name) = get_block_name(head_pos.0, head_pos.1, head_pos.2) {
            if !is_breakable(&name) || !is_safe(&name) {
                return false;
            }
            mine_block(head_pos);
            return true;
        }
    }

    // 2. 垫脚（Pillaring）逻辑
    let start_y = (target.1 - 1.0).floor() as i32;
    let feet_block = (f2i(target.0), start_y, f2i(target.2));

    if pos.1 >= (feet_block.1 as f64 + 0.2) {
        if is_air(feet_block.0, feet_block.1, feet_block.2) {
            place_block(feet_block.0, feet_block.1, feet_block.2);
        }
    } else if pos.1 < (feet_block.1 as f64 + 0.1) {
        jump();
    }
    true
}

pub fn start_move_precise(target: (f64, f64, f64)) {
    let bot = bot();
    let pos = get_position();
    let dx = target.0 - pos.0;
    let dz = target.2 - pos.2;
    let dist_sq = dx * dx + dz * dz;

    if dist_sq < 0.0225 {
        stop();
        let _ = bot.set_crouching(false);
        return;
    }
    send_chat("precise");
    look_at(target.0, target.1 + 0.62, target.2);
    let _ = bot.set_crouching(dist_sq < 1.0);
    walk_forward();
}

pub fn check_stepped(target: (f64, f64, f64), kind: &StepKind) -> StepStatus {
    let pos = get_position();
    let dx = target.0 - pos.0;
    let dz = target.2 - pos.2;
    let dy = target.1 - pos.1;

    match kind {
        StepKind::Precise => {
            if (dx * dx + dz * dz) < 0.07 && dy.abs() < 0.2 {
                send_chat("precise_true");
                StepStatus::Reached
            } else {
                StepStatus::FarAway
            }
        }
        _ => {
            if (dx * dx + dz * dz) < 0.13 && dy.abs() < 0.2 {
                StepStatus::Reached
            } else if (dx * dx + dz * dz) < 0.27 && dy.abs() < 0.3 {
                StepStatus::Near
            } else {
                StepStatus::FarAway
            }
        }
    }
}

pub async fn exec_path() {
    if IS_EXECUTING.swap(true, Ordering::AcqRel) {
        return;
    }
    if let Err(reason) = exec_path_one_step().await {
        println!("[DEBUG] exec_path error: {reason}");
    }
    reset_executing();
}

async fn exec_path_one_step() -> Result<(), String> {
    let bot = bot();
    if *IS_PAUSE.lock().unwrap() {
        return Ok(());
    }
    if TARGET.lock().unwrap().is_none() && CUR_STEP.lock().unwrap().is_none() && PATH_CACHE.lock().unwrap().is_empty() {
        return Ok(());
    }
    
    // 路径已改变：重新算路
    if {
        let mut tc = IS_TARGET_CHANGE.lock().unwrap();
        if *tc {
            *tc = false;
            true
        } else {
            false
        }
    } {
        send_chat("target change");
        VISITED_CACHE.lock().unwrap().clear();
        BEST_FATHER.lock().unwrap().clear();
        let pos = get_position();
        let goal = *TARGET.lock().unwrap();
        println!("[DEBUG] exec_path: IS_TARGET_CHANGE, pos={pos:?}, target={goal:?}");
        if let Some(g) = goal {
            if !compute_path(pos, g) {
                *IS_PAUSE.lock().unwrap() = true;
                return Err("no path".into());
            }
            let cache = VISITED_CACHE.lock().unwrap();
            let Some(cost) = cache.get(&(g.0, g.1, g.2)) else {
                return Err("no path".into());
            };
            if *is_debug.lock().unwrap() {
                send_chat(&format!(
                    "[DEBUG] path computed, {} waypoints, estimate {} cost",
                    PATH_CACHE.lock().unwrap().len(), cost
                ));
            }
        }
    }

    // 挖掘进行中
    if *IS_MINING.lock().unwrap() {
        if !bot.is_mining() {
            *IS_MINING.lock().unwrap() = false;
        } else {
            return Ok(());
        }
    }

    // 当前步骤进行中
    let step_opt = CUR_STEP.lock().unwrap().clone();
    if let Some(step) = step_opt {
        let config = CONFIG.lock().unwrap();
        if step.start_time.elapsed() > config.movement_timeout || *TRIED_TIMES.lock().unwrap() >= 6 {
            stop();
            *CUR_STEP.lock().unwrap() = None;
            *IS_TARGET_CHANGE.lock().unwrap() = true;
            return Err("Step timeout, repathing".into());
        }
        drop(config);
        
        match check_stepped(step.target, &step.kind) {
            StepStatus::Reached => {
                stop();
                *CUR_STEP.lock().unwrap() = None;
                return Ok(());
            }
            StepStatus::Near | StepStatus::FarAway => {
                if protection_time.lock().unwrap().elapsed() > std::time::Duration::from_millis(10) {
                    let current_trend = { *CURRENT_TREND.lock().unwrap() };
                    if current_trend == MovementTrend::DriftingAway {
                        start_move_precise(step.target);

                        let mut step_guard = CUR_STEP.lock().unwrap();
                        if let Some(ref mut current_active_step) = *step_guard {
                            current_active_step.kind = StepKind::Precise;
                            current_active_step.start_time = Instant::now();
                            *TRIED_TIMES.lock().unwrap() += 1;
                        }

                        send_chat("[System] Drifting! Switching to Precise mode.");
                        return Ok(());
                    }
                }
            }
        }

        match step.kind {
            StepKind::Forward => { start_move_forward(step.target); }
            StepKind::ForwardUp => { start_move_forward_up(step.target); }
            StepKind::Down => { start_move_down(step.target); }
            StepKind::Up => { start_move_up(step.target); }
            StepKind::Diagonal => { start_move_diagonal(step.target); }
            StepKind::Precise => { start_move_precise(step.target); }
        }

        return Ok(());
    }

    *protection_time.lock().unwrap() = Instant::now();
    *TRIED_TIMES.lock().unwrap() = 0;

    // 取下一个路径点
    let next = match PATH_CACHE.lock().unwrap().pop_front() {
        Some(n) => n,
        None => {
            stop();
            *TARGET.lock().unwrap() = None;
            return Ok(());
        }
    };
    let target = (next.0 + 0.5, next.1, next.2 + 0.5);

    let pos = get_position();
    let dx = target.0 - pos.0;
    let dz = target.2 - pos.2;
    let dist = (dx * dx + dz * dz).sqrt();
    let dy = target.1 - pos.1;

    let kind = if dist < 0.15 && dy.abs() < 0.2 {
        return Ok(());
    } else if dy.abs() > 0.5 {
        if dist < 0.3 {
            if dy > 0.0 { StepKind::Up } else { StepKind::Down }
        } else {
            if dy > 0.3 { StepKind::ForwardUp } else { StepKind::Forward }
        }
    } else if dist > 0.5 {
        if (dx.abs() - dz.abs()).abs() > 0.06 {
            StepKind::Forward
        } else {
            StepKind::Diagonal
        }
    } else {
        StepKind::Precise
    };

    let ok = match kind {
        StepKind::Forward => start_move_forward(target),
        StepKind::Diagonal => start_move_diagonal(target),
        StepKind::ForwardUp => start_move_forward_up(target),
        StepKind::Down => start_move_down(target),
        StepKind::Up => start_move_up(target),
        StepKind::Precise => { start_move_precise(target); true }
    };

    if !ok {
        stop();
        *IS_TARGET_CHANGE.lock().unwrap() = true;
        return Err("Cannot move, repathing".into());
    }

    *CUR_STEP.lock().unwrap() = Some(ActiveStep {
        kind,
        target,
        start_time: Instant::now(),
    });
    Ok(())
}

fn INIT() {
    let bot = bot();
    let pos = get_position();
    {
        let mut sh = SURFACE_HEIGHT.lock().unwrap();
        *sh = cal_surface_height(f2i(pos.0), f2i(pos.2));
    }
    parse_hardness(PATH);
    *is_init.lock().unwrap() = true;
    let _ = cal_overall_efficiency();

    tokio::spawn(async move {
        println!("[System] High-frequency exec_path task started (50Hz).");
        let mut interval = tokio::time::interval(Duration::from_millis(20));
        loop {
            interval.tick().await;
            exec_path().await;
        }
    });

    let _bot_clone = bot.clone();
    tokio::spawn(async move {
        println!("[System] High-frequency distance monitor started.");
        let mut interval = tokio::time::interval(Duration::from_millis(10));
        let mut history = std::collections::VecDeque::with_capacity(20);

        loop {
            interval.tick().await;

            let active_step = {
                let guard = CUR_STEP.lock().unwrap();
                guard.clone()
            };

            if let Some(step) = active_step {
                let (px, py, pz) = get_position();
                let (tx, ty, tz) = step.target;

                let dist_sq = (px - tx).powi(2) + (py - ty).powi(2) + (pz - tz).powi(2);

                if history.is_empty() {
                    for _ in 0..20 {
                        history.push_back(dist_sq);
                    }
                }
                history.push_back(dist_sq);
                history.pop_front();

                let mut trend_guard = CURRENT_TREND.lock().unwrap();
                let first = history.front().unwrap();
                let diff = dist_sq - *first;

                if diff < -0.05 {
                    *trend_guard = MovementTrend::ClosingIn;
                } else if diff > 0.05 {
                    *trend_guard = MovementTrend::DriftingAway;
                } else {
                    *trend_guard = MovementTrend::Stuck;
                }

                let mut last = last_dist.lock().unwrap();
                *last = dist_sq;
            } else {
                history.clear();
                let mut last = last_dist.lock().unwrap();
                *last = 9999.0;
                let mut trend_guard = CURRENT_TREND.lock().unwrap();
                *trend_guard = MovementTrend::Stuck;
            }
        }
    });
}

pub async fn tick() {
    let bot = bot();
    let tick_val = {
        let mut t = TICK.lock().unwrap();
        *t += 1;
        *t
    };

    if !*is_init.lock().unwrap() {
        INIT();
    }
    if tick_val % 6 == 0 {
        check_change(bot, tick_val);
    }

    //检查区块更新
    if tick_val % 20 == 0{
        check_chunk_update(get_position());
    }
}
