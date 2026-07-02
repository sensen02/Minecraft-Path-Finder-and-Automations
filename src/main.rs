extern crate core;

use azalea::BlockPos;
use azalea::WalkDirection;
use azalea::app::PluginGroup;
use azalea::block::BlockState;
use azalea::bot::DefaultBotPlugins;
use azalea::entity::Position;
use azalea::prelude::*;

pub mod algo;

#[derive(Clone, Component, Default)]
pub struct State {}

async fn handle(bot: Client, event: Event, _state: State) -> anyhow::Result<()> {
    let _ = algo::BOT.set(bot.clone());
    match event {
        Event::Spawn => {
            let pos = bot.component::<Position>()?;
            println!("Spawned at ({}, {}, {})", pos.x, pos.y, pos.z);
        }
        Event::Tick => {
            algo::tick().await;
        }
        Event::Chat(packet) => {
            let msg = packet.content();
            let sender = packet.sender();
            println!("[DEBUG] Chat: msg={msg:?}, sender={sender:?}");
            if msg.starts_with('!') {
                if let Some(ref sender_name) = sender {
                    match bot.player_uuid_by_username(sender_name) {
                        Ok(Some(uuid)) => {
                            if let Some(entity) = bot.entity_by_uuid(uuid) {
                                algo::handle_chat(&msg, sender_name, entity);
                            } else {
                                println!("[DEBUG] entity not found for uuid {uuid}");
                            }
                        }
                        Ok(None) => println!("[DEBUG] uuid not found for {sender_name}"),
                        Err(e) => println!("[DEBUG] uuid lookup error: {e}"),
                    }
                } else {
                    println!("[DEBUG] no sender in chat packet");
                }
            }
        }
        Event::Disconnect(reason) => {
            println!("Disconnected: {reason:?}");
        }
        _ => {}
    }
    Ok(())
}

// ============================================================
// Helpers
// ============================================================

pub fn get_block(x: i32, y: i32, z: i32) -> Option<BlockState> {
    let bot = algo::bot();
    let world = bot.world().ok()?;
    world.read().get_block_state(BlockPos::new(x, y, z))
}

pub fn get_position() -> (f64, f64, f64) {
    let bot = algo::bot();
    let pos = bot.component::<Position>().unwrap();
    (pos.x, pos.y, pos.z)
}

pub fn is_air(x: i32, y: i32, z: i32) -> bool {
    get_block(x, y, z).is_none_or(|b| b.is_air())
}

pub fn look_at(target_x: f64, target_y: f64, target_z: f64) {
    let bot = algo::bot();

    // 1. 获取位置并立即复制值，使 Position 读锁在 if 结束后立即释放
    let bot_pos = if let Ok(pos) = bot.component::<Position>() {
        Some((pos.x, pos.y, pos.z))
    } else {
        None
    };

    // 2. 在锁已经释放的安全状态下计算并调用 bot.look_at
    if let Some(pos) = bot_pos {
        let dx = target_x - pos.0;
        let dy = target_y - (pos.1 + 1.62);
        let dz = target_z - pos.2;
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist > 0.0001 {
            let scale = 100.0 / dist;
            let proj_x = pos.0 + dx * scale;
            let proj_y = (pos.1 + 1.62) + dy * scale;
            let proj_z = pos.2 + dz * scale;
            bot.look_at(azalea::Vec3::new(proj_x, proj_y, proj_z));
            return;
        }
    }
    bot.look_at(azalea::Vec3::new(target_x, target_y, target_z));
}

pub fn walk_forward() {
    algo::bot().walk(WalkDirection::Forward);
}

pub fn stop() {
    let bot = algo::bot();
    bot.walk(WalkDirection::None);
    let _ = bot.set_crouching(false);
}

pub fn jump() {
    algo::bot().jump();
}

pub fn send_chat(msg: &str) {
    algo::bot().chat(msg);
}

// ============================================================
// Entry
// ============================================================
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // 过滤 azalea 库的刷屏错误（set_entity_data 解析失败）
    unsafe {
        std::env::set_var(
            "RUST_LOG",
            std::env::var("RUST_LOG").unwrap_or_default()
                + ",azalea_client::plugins::connection=off",
        );
    }
    let bot_plugins = DefaultBotPlugins
        .build()
        .disable::<azalea::pathfinder::PathfinderPlugin>();

    ClientBuilder::new_without_plugins()
        .add_plugins(azalea::DefaultPlugins)
        .add_plugins(bot_plugins)
        .set_handler(handle)
        .start(Account::offline("PaperBot"), "localhost")
        .await;

    Ok(())
}
