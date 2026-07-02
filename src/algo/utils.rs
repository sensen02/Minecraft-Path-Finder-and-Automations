use std::collections::{HashMap, VecDeque};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::time::Instant;
use std::fs;
use azalea::Client;
use azalea::inventory::ItemStack;
use azalea::block::{BlockState, BlockTrait};
use azalea_inventory::operations::SwapClick;
use azalea_physics::collision::BlockWithShape;

use crate::{get_block, get_position};

// ============ Data Types ============
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum MovementTrend {
    ClosingIn,      // 正在靠近
    DriftingAway,   // 正在远离
    Stuck,          // 卡住了
}

#[derive(PartialEq, Debug)]
pub enum MoveStatus {
    Finished,
    Moving,
    ERROR,
    NoMaterials,
    Blocked(String),
}

pub enum StepStatus {
    Reached,
    Near,
    FarAway,
}

#[derive(Clone, PartialEq, Debug)]
pub enum StepKind {
    Forward,
    ForwardUp,
    Diagonal,
    Down,
    Up,
    Precise,
}

#[derive(Clone, Debug)]
pub struct ActiveStep {
    pub kind: StepKind,
    pub target: (f64, f64, f64),
    pub start_time: Instant,
}

pub type FoodData = (i32, f64);

#[derive(Clone, Debug)]
pub struct PickaxeInfo {
    pub item_kind: u16,
    pub enchantments: Vec<(String, u8)>,
}

impl PickaxeInfo {
    pub fn from_item(item: &ItemStack) -> Option<Self> {
        let kind = item.kind();
        let name = format!("{:?}", kind).to_lowercase();
        if !name.contains("pickaxe") {
            return None;
        }
        let enchantments = Vec::new(); // azalea does not easily expose enchantments directly in this way, keeping as empty Vec
        Some(PickaxeInfo {
            item_kind: kind as u16,
            enchantments,
        })
    }
}

// ============ Global variables & Caches ============
pub static BOT: OnceLock<Client> = OnceLock::new();

/*
struct ChunkData {
    blocks: [[[u16; 16]; 16]; 16], // 存16层方块，共4096个u16
}

static WORLD_CACHE: LazyLock<RwLock<HashMap<(i32, i32), ChunkData>>> = LazyLock::new(|| {
    RwLock::new(HashMap::new())
});
*/

pub fn bot() -> &'static Client {
    BOT.get().expect("BOT has not been initialized yet")
}

pub type WorldCache = HashMap<(i32, i32, i32), Option<BlockState>>;
pub static SURFACE_HEIGHT: LazyLock<Mutex<i32>> = LazyLock::new(|| Mutex::new(64));
pub static BLOCK_CACHE: LazyLock<Mutex<WorldCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));
pub static PATH_CACHE: LazyLock<Mutex<VecDeque<(f64, f64, f64)>>> = LazyLock::new(|| Mutex::new(VecDeque::new()));

pub static VISITED_CACHE: LazyLock<Mutex<HashMap<(i32, i32, i32), f64>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub static BEST_FATHER: LazyLock<Mutex<HashMap<(i32, i32, i32), (i32, i32, i32)>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub static HARDNESS: LazyLock<Mutex<HashMap<String, f64>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
pub static BEST_EFFICIENCY: LazyLock<Mutex<f64>> = LazyLock::new(|| Mutex::new(1.0));

pub const PATH: &str = r"C:\Users\sense\my-paper\src\hardness.txt";

pub static CURRENT_TREND: LazyLock<Mutex<MovementTrend>> = LazyLock::new(|| Mutex::new(MovementTrend::ClosingIn));
pub static last_dist: LazyLock<Mutex<f64>> = LazyLock::new(|| Mutex::new(99.9));

pub static IS_MINING: LazyLock<Mutex<bool>> = LazyLock::new(|| Mutex::new(false));
pub static TARGET: LazyLock<Mutex<Option<(i32, i32, i32)>>> = LazyLock::new(|| Mutex::new(None));
pub static IS_PAUSE: LazyLock<Mutex<bool>> = LazyLock::new(|| Mutex::new(false));
pub static IS_TARGET_CHANGE: LazyLock<Mutex<bool>> = LazyLock::new(|| Mutex::new(false));
pub static CUR_STEP: LazyLock<Mutex<Option<ActiveStep>>> = LazyLock::new(|| Mutex::new(None));
pub static IS_EXECUTING: AtomicBool = AtomicBool::new(false);

pub fn reset_executing() {
    IS_EXECUTING.store(false, AtomicOrdering::Release);
}

pub static TRIED_TIMES: LazyLock<Mutex<i32>> = LazyLock::new(|| Mutex::new(0));
pub static protection_time: LazyLock<Mutex<Instant>> = LazyLock::new(|| Mutex::new(Instant::now()));
pub static is_init: LazyLock<Mutex<bool>> = LazyLock::new(|| Mutex::new(false));
pub static is_debug: LazyLock<Mutex<bool>> = LazyLock::new(|| Mutex::new(true));
pub static tot_block: LazyLock<Mutex<i32>> = LazyLock::new(|| Mutex::new(0));
pub static HEALTH: LazyLock<Mutex<f64>> = LazyLock::new(|| Mutex::new(0.0));
pub static TICK: LazyLock<Mutex<u64>> = LazyLock::new(|| Mutex::new(0));

pub static FOOD_MAP: LazyLock<HashMap<&'static str, FoodData>> = LazyLock::new(|| {
    let mut m = HashMap::new();
    m.insert("minecraft:cooked_beef", (8, 12.8));
    m.insert("minecraft:cooked_porkchop", (8, 12.8));
    m.insert("minecraft:cooked_mutton", (6, 9.6));
    m.insert("minecraft:cooked_chicken", (6, 7.2));
    m.insert("minecraft:cooked_rabbit", (5, 6.0));
    m.insert("minecraft:cooked_salmon", (6, 9.6));
    m.insert("minecraft:cooked_cod", (5, 6.0));
    m.insert("minecraft:beef", (3, 1.8));
    m.insert("minecraft:porkchop", (3, 1.8));
    m.insert("minecraft:mutton", (2, 1.2));
    m.insert("minecraft:chicken", (2, 1.2));
    m.insert("minecraft:rabbit", (2, 1.8));
    m.insert("minecraft:cod", (2, 0.4));
    m.insert("minecraft:salmon", (2, 0.4));
    m.insert("minecraft:bread", (5, 6.0));
    m.insert("minecraft:pumpkin_pie", (8, 4.8));
    m.insert("minecraft:cake", (14, 2.8));
    m.insert("minecraft:cookie", (2, 0.4));
    m.insert("minecraft:mushroom_stew", (6, 7.2));
    m.insert("minecraft:beetroot_soup", (6, 7.2));
    m.insert("minecraft:rabbit_stew", (10, 12.0));
    m.insert("minecraft:carrot", (3, 3.6));
    m.insert("minecraft:potato", (1, 1.2));
    m.insert("minecraft:baked_potato", (5, 6.0));
    m.insert("minecraft:beetroot", (1, 1.2));
    m.insert("minecraft:apple", (4, 2.4));
    m.insert("minecraft:golden_apple", (4, 9.6));
    m.insert("minecraft:enchanted_golden_apple", (4, 9.6));
    m.insert("minecraft:chorus_fruit", (4, 2.4));
    m.insert("minecraft:melon_slice", (2, 1.2));
    m.insert("minecraft:sweet_berries", (2, 0.4));
    m.insert("minecraft:glow_berries", (2, 0.4));
    m.insert("minecraft:dried_kelp", (1, 0.6));
    m.insert("minecraft:honey_bottle", (6, 1.2));
    m.insert("minecraft:pufferfish", (1, 1.2));
    m.insert("minecraft:tropical_fish", (1, 1.0));
    m
});

pub fn get_food_data(item_id: &str) -> Option<FoodData> {
    FOOD_MAP.get(item_id).copied()
}

// ============ Utility Functions ============

pub fn f2i(x: f64) -> i32 {
    x.floor() as i32
}

/*
pub fn get_block_local(x: i32, y: i32, z: i32) -> BlockState {
    // 位运算转坐标
    let chunk_x = x >> 4;
    let chunk_z = z >> 4;
    let local_x = (x & 15) as usize;
    let local_z = (z & 15) as usize;
    let local_y = y as usize;
    
    let block_id = {
        let cache = WORLD_CACHE.read().unwrap();
        cache.get(&(chunk_x, chunk_z))
            .and_then(|chunk| {
                chunk.blocks.get(local_y)
                    .and_then(|layer| layer.get(local_z))
                    .and_then(|row| row.get(local_x))
                    .copied()
            })
            .unwrap_or(0) // 0 = AIR
    };

    BlockState::from_id(block_id)
}
pub fn block_to_chunk_id (x:i32,z:i32) -> (i32,i32,i32,i32) {//注意这里的返回值是chunk pos + block in trunk pos
    let chunk_x = x >> 4;
    let chunk_z = z >> 4;
    let pos_in_x = x - chunk_x * 16;
    let pos_in_z = z - chunk_z * 16;
    return (chunk_x, pos_in_x, pos_in_z, chunk_z);
}
//遍历当前区块储存
pub fn store_chunk (x:i32, z:i32) {
    let mut cache = WORLD_CACHE.write().unwrap();
    cache.insert(x,z);
    if let Some(chunk) = cache.get_mut(&(x, z)) {
        for bx in 0..=15 {
            for bz in 0..=15 {
                for by in 0..=383 {
                    chunk.blocks[by][bz][bx] = get_block(bx, by, bz);
                }
            }
        }
    }
}

//储存玩家视距
pub fn store_player_world (sight: i32) {
    let vec = get_position();
    let (chunk_x, chunk_z, pos_in_x, pos_in_z) = block_to_chunk_id(vec.0 as i32,vec.1 as i32);
    //扩展sight格
    for dx in -sight..=sight {
        for dz in -sight..=sight {
            if dx.abs() +dz.abs() <= sight {
                let cr_chunk_x = chunk_x + dx;
                let cr_chunk_z = chunk_z + dz;
                if let Some(chunk) = cache.get_mut(&(cr_chunk_x, cr_chunk_z)) {
                    continue;
                }//已经存在
                store_chunk(cr_chunk_x, cr_chunk_z);
            }
        }
    }
}
*/

pub fn block_to_chunk_id (x:i32,z:i32) -> (i32,i32,i32,i32) {//注意这里的返回值是chunk pos + block in trunk pos
    let chunk_x = x >> 4;
    let chunk_z = z >> 4;
    let pos_in_x = x - chunk_x * 16;
    let pos_in_z = z - chunk_z * 16;
    return (chunk_x, pos_in_x, pos_in_z, chunk_z);
}

pub fn chunk_pos_to_block(x: i32, y: i32, z: i32, tx: i32, tz: i32) -> (i32, i32, i32) {

    let abs_x = tx * 16 + x;
    let abs_z = tz * 16 + z;
    let abs_y = y;

    (abs_x, abs_y, abs_z)
}

pub fn is_air(x: i32, y: i32, z: i32) -> bool {
    let _bot = bot();
    get_block(x, y, z).is_none_or(|b| b.is_air() || b.is_collision_shape_empty())
}

pub fn get_block_name(x: i32, y: i32, z: i32) -> Option<String> {
    let _bot = bot();
    let state = get_block(x, y, z)?;
    let block_id = Box::<dyn BlockTrait>::from(state).id();
    Some(format!("minecraft:{}", block_id))
}

pub fn block_state_name(state: &BlockState) -> String {
    let block_id = Box::<dyn BlockTrait>::from(state.clone()).id();
    format!("minecraft:{}", block_id)
}

pub fn is_breakable(name: &str) -> bool {
    let blacklist = super::chat::block_cannot_break.lock().unwrap();
    !blacklist.contains(name)
}

pub fn is_safe(block_id: &str) -> bool {
    !super::chat::block_dangerous.lock().unwrap().contains(block_id)
}

pub fn cal_surface_height(x: i32, z: i32) -> i32 {
    let mut y = 320;
    while y >= -64 {
        if let Some(block) = get_block(x, y, z) {
            if block.is_air() {
                y -= 1;
                continue;
            } else {
                return y;
            }
        } else {
            return -64;
        }
    }
    -64
}

pub fn cal_chunk_surface_height(tx:i32,tz:i32) -> i32 {
    let x = tx*16;
    let y = tz*16;
    return cal_surface_height(x, y);
}

pub fn get_fall_protection_level() -> i32 {
    0
}

pub fn get_player_chunk() -> (i32, i32) {
    let (x, _, z) = get_position();
    let chunk_x = (x / 16.0).floor() as i32;
    let chunk_z = (z / 16.0).floor() as i32;
    (chunk_x, chunk_z)
}

pub fn update_health() {
    let bot = bot();
    if let Ok(health_ptr) = bot.component::<azalea::entity::metadata::Health>() {
        let mut h = HEALTH.lock().unwrap();
        *h = **health_ptr as f64;
    }
}

pub fn check_change(_bot: &Client, tick: u64) {
    if tick / 20 == 0 {
        count_usable_blocks();
    }
    update_health();
}

pub fn parse_hardness(path: &str) {
    let content = fs::read_to_string(path).unwrap();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("--") {
            continue;
        }
        if let Some((key, val)) = line.trim_start_matches('[').trim_end_matches(',').split_once("] = ") {
            let key = key.trim_matches(|c| c == '\'' || c == '"');
            if let Ok(v) = val.trim().parse::<f64>() {
                HARDNESS.lock().unwrap().insert(key.to_string(), v);
            }
        }
    }
}

// ============ Inventory utilities ============

pub fn get_pickaxe() -> (Option<PickaxeInfo>, i32) {
    let bot = bot();
    let inventory = match bot.get_inventory() {
        Ok(inv) => inv,
        Err(_) => return (None, -1),
    };
    let menu = match inventory.menu() {
        Ok(Some(m)) => m,
        _ => return (None, -1),
    };
    let mut best_pickaxe: Option<PickaxeInfo> = None;
    let mut best_efficiency = 0u8;
    let mut best_slot: i32 = -1;
    let slots = 9..=44;
    for slot_id in slots {
        if let Some(item) = menu.slot(slot_id) {
            if item.is_empty() {
                continue;
            }
            if let Some(pickaxe_info) = PickaxeInfo::from_item(&item) {
                let efficiency_level = pickaxe_info
                    .enchantments
                    .iter()
                    .find(|(name, _)| name.contains("efficiency"))
                    .map(|(_, level)| *level)
                    .unwrap_or(0);

                if efficiency_level > best_efficiency {
                    best_efficiency = efficiency_level;
                    best_pickaxe = Some(pickaxe_info);
                    best_slot = slot_id as i32;
                }
            }
        }
    }
    (best_pickaxe, best_slot)
}

pub fn cal_overall_efficiency() -> (f64, i32) {
    let _bot = bot();
    if let (Some(pickaxe), best_slot) = get_pickaxe() {
        let efficiency_level = pickaxe.enchantments.iter()
            .find(|(name, _)| name.contains("efficiency"))
            .map(|(_, lvl)| *lvl as f64)
            .unwrap_or(0.0);
        
        let unbreaking_level = pickaxe.enchantments.iter()
            .find(|(name, _)| name.contains("unbreaking"))
            .map(|(_, lvl)| *lvl as f64)
            .unwrap_or(0.0);
        
        let base_speed = 1.0;
        let config = super::chat::CONFIG.lock().unwrap();
        let efficiency_multiplier = 1.0 + efficiency_level * config.enchant_efficiency_bonus;
        let unbreaking_multiplier = 1.0 + unbreaking_level * config.enchant_unbreaking_bonus;
        
        let overall = base_speed * efficiency_multiplier * unbreaking_multiplier;
        *BEST_EFFICIENCY.lock().unwrap() = overall;
        (overall, best_slot)
    } else {
        (1.0, -1)
    }
}

pub fn get_overall_efficiency() -> f64 {
    *BEST_EFFICIENCY.lock().unwrap()
}

pub fn count_usable_blocks() {
    let bot = bot();
    let mut total = 0u32;
    let inventory = match bot.get_inventory() {
        Ok(inv) => inv,
        Err(_) => return,
    };
    let whitelist = super::chat::BUILD_BLOCKS_WHITELIST.lock().unwrap();
    if let Some(slots) = inventory.slots() {
        for stack in slots {
            let item_kind = stack.kind();
            let item_id = format!("minecraft:{:?}", item_kind).to_lowercase();

            if whitelist.iter().any(|b| item_id.contains(b)) {
                total += stack.count() as u32;
            }
        }
    }
    *tot_block.lock().unwrap() = total as i32;
}

pub fn swap_to_best_pickaxe() {
    let bot = bot();
    let inv = bot.get_inventory().unwrap();
    let menu = match inv.menu().unwrap() {
        Some(m) => m,
        None => return,
    };
    let hotbar_start = 36;
    let hotbar_slots = hotbar_start..=44;
    let main_inv = 9..=35;

    for slot in main_inv {
        if let Some(name) = menu.slot(slot) {
            if !name.is_empty() && format!("{:?}", name.kind()).to_lowercase().contains("pickaxe") {
                inv.click(SwapClick {
                    source_slot: slot as u16,
                    target_slot: bot.selected_hotbar_slot().unwrap(),
                });
                return;
            }
        }
    }
    let cur = bot.selected_hotbar_slot().unwrap() as usize;
    for slot in hotbar_slots {
        if slot == hotbar_start + cur {
            continue;
        }
        if let Some(name) = menu.slot(slot) {
            if !name.is_empty() && format!("{:?}", name.kind()).to_lowercase().contains("pickaxe") {
                inv.click(SwapClick {
                    source_slot: slot as u16,
                    target_slot: cur as u8,
                });
                return;
            }
        }
    }
}

pub fn swap_to_usable_block() {
    let bot = bot();
    let inv = bot.get_inventory().unwrap();
    let menu = match inv.menu().unwrap() {
        Some(m) => m,
        None => return,
    };
    let main_inv = 9..=35;
    let whitelist = super::chat::BUILD_BLOCKS_WHITELIST.lock().unwrap();

    for slot in main_inv {
        if let Some(item) = menu.slot(slot) {
            if item.is_empty() {
                continue;
            }
            let item_id = format!("minecraft:{:?}", item.kind()).to_lowercase();
            if whitelist.iter().any(|b| item_id.contains(b)) {
                inv.click(SwapClick {
                    source_slot: slot as u16,
                    target_slot: bot.selected_hotbar_slot().unwrap(),
                });
                return;
            }
        }
    }
}

pub fn euclidean_dist(p1: (i32, i32, i32), p2: (i32, i32, i32)) -> f64 {
    let dx = (p1.0 - p2.0) as f64;
    let dy = (p1.1 - p2.1) as f64;
    let dz = (p1.2 - p2.2) as f64;
    (dx * dx + dy * dy + dz * dz).sqrt()
}
