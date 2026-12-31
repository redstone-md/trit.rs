use super::*;

#[test]
fn checkpoints_keep_the_first_and_the_latest() {
    let config = crate::testing::tiny_hybrid_config(20, 64);
    let mut cache = KvCache::new(&config, 1, 64, DType::F32).unwrap();
    cache.set_max_checkpoints(3);
    for _ in 0..5 {
        cache.advance(4);
        cache.checkpoint();
        // Checkpointing twice at one position records it once.
        cache.checkpoint();
    }
    assert_eq!(cache.checkpoints().collect::<Vec<_>>(), [4, 16, 20]);
    assert_eq!([3, 4, 15, 19, 20, 30].map(|n| cache.reachable(n)), [0, 4, 4, 16, 20, 20]);
    assert_eq!(cache.truncate(18), 16);
    assert_eq!(cache.checkpoints().collect::<Vec<_>>(), [4, 16]);
    // Saved states restore the same positions, up to their last checkpoint.
    let saved = cache.save();
    assert_eq!((saved.len(), saved.reachable(10), saved.reachable(40)), (16, 4, 16));
    let mut other = KvCache::new(&config, 1, 64, DType::F32).unwrap();
    assert_eq!(other.restore(&saved, 12).unwrap(), 4);
    assert_eq!((other.len(), other.checkpoints().collect::<Vec<_>>()), (4, vec![4]));
    // A cap of one keeps the checkpoint restored to.
    other.set_max_checkpoints(1);
    assert_eq!(other.restore(&saved, 40).unwrap(), 16);
    assert_eq!(other.checkpoints().collect::<Vec<_>>(), [16]);
    assert!(KvCache::new(&config, 1, 64, DType::F16).unwrap().restore(&saved, 12).is_err());
    cache.clear();
    assert_eq!(cache.checkpoints().count(), 0);
}

#[test]
fn shared_value_caches_save_only_their_keys() {
    let mut config = TransformerConfig::new(20, 32, 2, 2, 2, 64);
    config.mla =
        Some(crate::models::MlaConfig { q_lora_rank: 0, kv_lora_rank: 8, qk_nope_head_dim: 4, qk_rope_head_dim: 4, v_head_dim: 4 });
    let mut cache = KvCache::new(&config, 1, 16, DType::F32).unwrap();
    let rows: Vec<f32> = (0..3 * 12).map(|x| x as f32).collect();
    for i in 0..2 {
        let LayerState::Attention(c) = cache.layer_mut(i) else { unreachable!("MLA layers") };
        c.append(&rows, &rows, 3);
    }
    cache.advance(3);
    cache.checkpoint();
    // MLA latent rows serve as keys and values: saved, written out and read back once.
    let saved = cache.save();
    assert!(saved.shape().shared_values);
    assert_eq!(saved.rows(0..3).len(), 3 * 2 * 12 * 4);
    let mut copy = CacheState::empty(saved.shape().clone());
    copy.push_rows(&saved.rows(0..3), 3, 3).unwrap();
    copy.push_checkpoint(3, &[]).unwrap();
    let mut other = KvCache::new(&config, 1, 16, DType::F32).unwrap();
    assert_eq!(other.restore(&copy, 3).unwrap(), 3);
    assert_eq!(other.save().rows(0..3), saved.rows(0..3));
}

#[test]
fn rotary_marks_survive_cuts_after_each_image() {
    let config = crate::testing::tiny_vision_config(false);
    let mut cache = KvCache::new(&config, 1, 64, DType::F32).unwrap();
    // One feed of 20 tokens: an 8-token image ending at 6 (4 positions),
    // another ending at 14 (3 positions).
    cache.advance(20);
    cache.set_position(6, 2);
    cache.set_position(14, 5);
    assert_eq!(cache.next_position(), 11);
    // A cut between the images keeps the first offset only.
    assert_eq!(cache.truncate(10), 10);
    assert_eq!(cache.next_position(), 6);
    // Re-marking an index replaces later marks; a mark matching the
    // running position adds nothing.
    cache.advance(10);
    cache.set_position(6, 3);
    assert_eq!(cache.next_position(), 17);
    cache.set_position(20, 17);
    assert_eq!(cache.rope_marks, [(6, 3)]);
    cache.clear();
    assert_eq!(cache.next_position(), 0);
}
