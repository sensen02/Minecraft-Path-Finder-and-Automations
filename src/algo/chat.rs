use std::collections::HashSet;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;
use azalea::EntityRef;
use crate::send_chat;
use super::utils::{f2i, TARGET, IS_TARGET_CHANGE, IS_PAUSE};

// ============ 可配置全局参数 ============
#[derive(Debug, Clone)]
pub struct Config {
    pub walk_cost: f64,
    pub break_cost: f64,
    pub jump_cost: f64,
    pub fall_cost: f64,
    pub enchant_efficiency_bonus: f64,
    pub enchant_unbreaking_bonus: f64,
    pub enchant_fallen_protection_bonus: f64,
    pub saturation_cost: f64,
    pub place_block_cost: f64,
    pub mag: f64,
    pub movement_timeout: Duration,
    pub cost_surface_move: f64,
    pub cost_ug_walk: f64,
    pub cost_ug_up: f64,
    pub cost_ug_down: f64,
    pub cost_damage: f64,
    pub LAPLACE_PATH_RADIUS: f64, // 柱体半径，可根据需要调整
}

impl Default for Config {
    fn default() -> Self {
        Config {
            walk_cost: 1.0,
            break_cost: 10.0,
            jump_cost: 2.0,
            fall_cost: 1.0,
            enchant_efficiency_bonus: 0.3,
            enchant_unbreaking_bonus: 0.2,
            enchant_fallen_protection_bonus: 0.2,
            saturation_cost: 0.5,
            place_block_cost: 6.0,
            mag: 1.0,
            movement_timeout: Duration::from_secs(2),
            cost_surface_move: 1.0,
            cost_ug_walk: 1.2,
            cost_ug_up: 2.5,
            cost_ug_down: 1.2,
            cost_damage: 40.0,
            LAPLACE_PATH_RADIUS:13.0,
        }
    }
}

pub static CONFIG: LazyLock<Mutex<Config>> = LazyLock::new(|| Mutex::new(Config::default()));

// 不可破坏方块黑名单
pub static block_cannot_break: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(|| Mutex::new({
    let mut set = HashSet::new();
    set.insert("minecraft:bedrock".to_string());
    set.insert("minecraft:barrier".to_string());
    set.insert("minecraft:command_block".to_string());
    set.insert("minecraft:structure_block".to_string());
    set.insert("minecraft:jigsaw".to_string());
    set.insert("minecraft:repeating_command_block".to_string());
    set.insert("minecraft:chain_command_block".to_string());
    set
}));

// 危险方块黑名单
pub static block_dangerous: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(|| Mutex::new({
    let mut set = HashSet::new();
    set.insert("minecraft:lava".to_string());
    set.insert("minecraft:flowing_lava".to_string());
    set.insert("minecraft:fire".to_string());
    set.insert("minecraft:flowing_water".to_string());
    set.insert("minecraft:water".to_string());
    set
}));

// 可用于搭路的白名单方块
pub static BUILD_BLOCKS_WHITELIST: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(|| Mutex::new({
    let mut set = HashSet::new();
    set.insert("minecraft:dirt".to_string());
    set.insert("minecraft:cobblestone".to_string());
    set.insert("minecraft:stone".to_string());
    set.insert("minecraft:netherrack".to_string());
    set.insert("minecraft:andesite".to_string());
    set.insert("minecraft:diorite".to_string());
    set.insert("minecraft:granite".to_string());
    set.insert("minecraft:deepslate".to_string());
    set.insert("minecraft:cobbled_deepslate".to_string());
    set.insert("minecraft:tuff".to_string());
    set
}));

pub fn handle_chat(msg: &str, sender_name: &str, sender: EntityRef) {
    println!("[DEBUG] handle_chat: msg={msg:?}, sender={sender_name}");
    if let Some(cmd) = msg.strip_prefix('!') {
        let mut parts = cmd.split_whitespace();
        let cmd_name = parts.next().unwrap_or("");
        
        let sender_pos = match sender.position() {
            Ok(p) => p,
            Err(_) => {
                println!("[DEBUG] failed to get sender position");
                return;
            }
        };

        match cmd_name {
            "help" => {
                send_chat("avaliable commands: stop, come, pause, resume, config, get, set ,blacklist, whitelist, dangerous")
            }
            "stop" => {
                *TARGET.lock().unwrap() = None;
                *IS_TARGET_CHANGE.lock().unwrap() = true;
                crate::stop();
                send_chat("Stopped moving.");
            }
            "come" => {
                let parts_vec: Vec<&str> = cmd.split_whitespace().collect();
                match parts_vec.len() {
                    1 => {
                        let pos = sender_pos;
                        *TARGET.lock().unwrap() = Some((f2i(pos.x), f2i(pos.y), f2i(pos.z)));
                        *IS_TARGET_CHANGE.lock().unwrap() = true;
                        send_chat(&format!("Coming to {}", sender_name));
                    }
                    4 => {
                        if let (Ok(x), Ok(y), Ok(z)) = (
                            parts_vec[1].parse::<i32>(),
                            parts_vec[2].parse::<i32>(),
                            parts_vec[3].parse::<i32>(),
                        ) {
                            *TARGET.lock().unwrap() = Some((x, y, z));
                            *IS_TARGET_CHANGE.lock().unwrap() = true;
                            send_chat(&format!("Coming to {} {} {}", x, y, z));
                        } else {
                            send_chat("ERR: Coordinates must be integers");
                        }
                    }
                    _ => send_chat("ERR: !come or !come <x> <y> <z>"),
                }
            }
            "pause" => {
                *IS_PAUSE.lock().unwrap() = true;
                crate::stop();
                send_chat("paused");
            }
            "resume" => {
                *IS_PAUSE.lock().unwrap() = false;
                send_chat("resumed");
            }
            "config" => {
                let cfg = CONFIG.lock().unwrap();
                send_chat(&format!(
                    "Config: walk_cost={:.1}, break_cost={:.1}, jump_cost={:.1}, fall_cost={:.1}, place_block_cost={:.1}, surface_move={:.1}, ug_walk={:.1}, ug_up={:.1}, ug_down={:.1}, damage_cost={:.1}",
                    cfg.walk_cost, cfg.break_cost, cfg.jump_cost, cfg.fall_cost, cfg.place_block_cost,
                    cfg.cost_surface_move, cfg.cost_ug_walk, cfg.cost_ug_up, cfg.cost_ug_down, cfg.cost_damage
                ));
            }
            "get" => {
                if let Some(param) = parts.next() {
                    let cfg = CONFIG.lock().unwrap();
                    match param {
                        "walk_cost" => send_chat(&format!("walk_cost = {}", cfg.walk_cost)),
                        "break_cost" => send_chat(&format!("break_cost = {}", cfg.break_cost)),
                        "jump_cost" => send_chat(&format!("jump_cost = {}", cfg.jump_cost)),
                        "fall_cost" => send_chat(&format!("fall_cost = {}", cfg.fall_cost)),
                        "place_block_cost" => send_chat(&format!("place_block_cost = {}", cfg.place_block_cost)),
                        "cost_surface_move" => send_chat(&format!("cost_surface_move = {}", cfg.cost_surface_move)),
                        "cost_ug_walk" => send_chat(&format!("cost_ug_walk = {}", cfg.cost_ug_walk)),
                        "cost_ug_up" => send_chat(&format!("cost_ug_up = {}", cfg.cost_ug_up)),
                        "cost_ug_down" => send_chat(&format!("cost_ug_down = {}", cfg.cost_ug_down)),
                        "cost_damage" => send_chat(&format!("cost_damage = {}", cfg.cost_damage)),
                        "movement_timeout" => send_chat(&format!("movement_timeout = {}s", cfg.movement_timeout.as_secs())),
                        _ => send_chat(&format!("Unknown parameter: {}", param)),
                    }
                } else {
                    send_chat("Usage: !get <parameter_name>");
                }
            }
            "set" => {
                if let (Some(param), Some(val_str)) = (parts.next(), parts.next()) {
                    if let Ok(val) = val_str.parse::<f64>() {
                        let mut cfg = CONFIG.lock().unwrap();
                        let mut success = true;
                        match param {
                            "walk_cost" => cfg.walk_cost = val,
                            "break_cost" => cfg.break_cost = val,
                            "jump_cost" => cfg.jump_cost = val,
                            "fall_cost" => cfg.fall_cost = val,
                            "place_block_cost" => cfg.place_block_cost = val,
                            "cost_surface_move" => cfg.cost_surface_move = val,
                            "cost_ug_walk" => cfg.cost_ug_walk = val,
                            "cost_ug_up" => cfg.cost_ug_up = val,
                            "cost_ug_down" => cfg.cost_ug_down = val,
                            "cost_damage" => cfg.cost_damage = val,
                            "movement_timeout" => cfg.movement_timeout = Duration::from_secs_f64(val),
                            _ => {
                                send_chat(&format!("Unknown parameter: {}", param));
                                success = false;
                            }
                        }
                        if success {
                            send_chat(&format!("Successfully set {} to {}", param, val));
                        }
                    } else {
                        send_chat("ERR: Value must be a number");
                    }
                } else {
                    send_chat("Usage: !set <parameter_name> <value>");
                }
            }
            "blacklist" => {
                let action = parts.next().unwrap_or("");
                match action {
                    "add" => {
                        if let Some(block) = parts.next() {
                            block_cannot_break.lock().unwrap().insert(block.to_string());
                            send_chat(&format!("Added {} to blacklist", block));
                        } else {
                            send_chat("Usage: !blacklist add <block_id>");
                        }
                    }
                    "remove" => {
                        if let Some(block) = parts.next() {
                            block_cannot_break.lock().unwrap().remove(block);
                            send_chat(&format!("Removed {} from blacklist", block));
                        } else {
                            send_chat("Usage: !blacklist remove <block_id>");
                        }
                    }
                    "" => {
                        let list = block_cannot_break.lock().unwrap();
                        let list_str = list.iter().cloned().collect::<Vec<_>>().join(", ");
                        send_chat(&format!("Blacklist: [{}]", list_str));
                    }
                    _ => send_chat("Usage: !blacklist [add/remove] [block_id]"),
                }
            }
            "dangerous" => {
                let action = parts.next().unwrap_or("");
                match action {
                    "add" => {
                        if let Some(block) = parts.next() {
                            block_dangerous.lock().unwrap().insert(block.to_string());
                            send_chat(&format!("Added {} to dangerous blocks", block));
                        } else {
                            send_chat("Usage: !dangerous add <block_id>");
                        }
                    }
                    "remove" => {
                        if let Some(block) = parts.next() {
                            block_dangerous.lock().unwrap().remove(block);
                            send_chat(&format!("Removed {} from dangerous blocks", block));
                        } else {
                            send_chat("Usage: !dangerous remove <block_id>");
                        }
                    }
                    "" => {
                        let list = block_dangerous.lock().unwrap();
                        let list_str = list.iter().cloned().collect::<Vec<_>>().join(", ");
                        send_chat(&format!("Dangerous blocks: [{}]", list_str));
                    }
                    _ => send_chat("Usage: !dangerous [add/remove] [block_id]"),
                }
            }
            "whitelist" => {
                let action = parts.next().unwrap_or("");
                match action {
                    "add" => {
                        if let Some(block) = parts.next() {
                            BUILD_BLOCKS_WHITELIST.lock().unwrap().insert(block.to_string());
                            send_chat(&format!("Added {} to build whitelist", block));
                        } else {
                            send_chat("Usage: !whitelist add <block_id>");
                        }
                    }
                    "remove" => {
                        if let Some(block) = parts.next() {
                            BUILD_BLOCKS_WHITELIST.lock().unwrap().remove(block);
                            send_chat(&format!("Removed {} from build whitelist", block));
                        } else {
                            send_chat("Usage: !whitelist remove <block_id>");
                        }
                    }
                    "" => {
                        let list = BUILD_BLOCKS_WHITELIST.lock().unwrap();
                        let list_str = list.iter().cloned().collect::<Vec<_>>().join(", ");
                        send_chat(&format!("Build whitelist: [{}]", list_str));
                    }
                    _ => send_chat("Usage: !whitelist [add/remove] [block_id]"),
                }
            }
            _ => send_chat("Unknown command. Supported: !stop, !come, !pause, !resume, !config, !get, !set, !blacklist, !dangerous, !whitelist"),
        }
    }
}
