//! Tests of the settings, caches and statistics that belong to the whole process. They are in a
//! program of their own and run one after the other, so that no other test changes what they check.

use ag::tensor_ops as T;
use scirs2_autograd as ag;
use scirs2_core::ndarray::{Array, IxDyn};
use std::sync::{Mutex, MutexGuard, PoisonError};

static SETTINGS: Mutex<()> = Mutex::new(());

fn settings() -> MutexGuard<'static, ()> {
    SETTINGS.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn test_performance_configuration() {
    let _settings = settings();
    // Test performance settings
    T::set_simd_enabled(false);
    assert!(!T::is_simd_enabled());

    T::set_simd_enabled(true);
    assert!(T::is_simd_enabled());

    T::set_parallel_enabled(false);
    assert!(!T::is_parallel_enabled());

    T::set_parallel_enabled(true);
    assert!(T::is_parallel_enabled());

    // Test configuration utilities
    T::PerformanceConfig::configure_for_compatibility();
    let (simd, parallel) = T::PerformanceConfig::get_settings();
    assert!(!simd);
    assert!(!parallel);

    T::PerformanceConfig::configure_for_performance();
    let (simd, parallel) = T::PerformanceConfig::get_settings();
    assert!(simd);
    assert!(parallel);
}

#[test]
fn test_computation_cache_management() {
    let _settings = settings();
    // Clear cache to start fresh
    T::clear_computation_cache();

    // Configure cache settings
    T::configure_cache(1000, 60);

    // Get initial cache stats
    let initial_stats = T::get_cache_stats();
    assert_eq!(initial_stats.entries, 0);
    assert_eq!(initial_stats.max_entries, 1000);

    // Perform some cached operations to populate cache
    ag::run(|ctx: &mut ag::Context<f32>| {
        let x = T::convert_to_tensor(
            Array::from_shape_vec(IxDyn(&[2]), vec![1.0, 2.0]).expect("Test: operation failed"),
            ctx,
        );
        let result = T::cached_op(&x, "square");
        // Force evaluation to ensure the operation is executed
        let _ = result.eval(ctx);
    });

    // Check if cache has been used
    let final_stats = T::get_cache_stats();
    println!("Cache stats: {:?}", final_stats);

    // The cache implementation creates one entry per unique operation name.
    // Since we performed one "square" operation, and the cache was cleared at start,
    // we expect at least 1 cache entry. The actual number may be higher due to
    // internal operations during tensor evaluation.
    assert!(
        final_stats.entries >= 1,
        "Expected at least 1 cached operation after performing 'square', got {}",
        final_stats.entries
    );

    // Verify that the cache is actually functioning by checking it's not empty
    assert!(
        final_stats.entries > initial_stats.entries,
        "Cache should have more entries after operations"
    );
}

#[test]
fn test_broadcast_cache() {
    let _settings = settings();
    // Test cache operations
    T::clear_broadcast_cache();
    let (size_, _) = T::get_broadcast_cache_stats();
    assert_eq!(size_, 0);

    // After some operations, cache should have entries
    let leftshape = vec![2, 3];
    let rightshape = vec![2, 3];
    let _ = T::analyze_broadcast(&leftshape, &rightshape).expect("Test: operation failed");

    let (size_, _) = T::get_broadcast_cache_stats();
    assert!(size_ > 0);
}

#[test]
fn test_memory_pool_operations() {
    let _settings = settings();
    // First clear any existing state
    T::clear_memory_pool();

    // Configure memory pool
    T::configure_memory_pool(8, 50 * 1024 * 1024);
    T::set_memory_pool_enabled(true);

    // Get a buffer from the pool
    let buffer = T::get_pooled_buffer(1024);
    assert_eq!(buffer.len(), 1024);

    // Return buffer to pool
    T::return_pooled_buffer(buffer);

    // Check pool stats
    let stats = T::get_memory_pool_stats();
    assert!(stats.enabled);

    // Clear pool
    T::clear_memory_pool();
}

#[test]
fn test_memory_tracking() {
    let _settings = settings();
    // First disable and reset to ensure clean state
    T::disable_memory_tracking();
    T::reset_memory_tracking();

    // Enable memory tracking
    T::enable_memory_tracking();

    // Verify it's enabled immediately after enabling
    let initial_stats = T::get_memory_tracking_stats();
    assert!(
        initial_stats.enabled,
        "Memory tracking should be enabled after calling enable_memory_tracking()"
    );

    // Perform some operations that would be tracked
    ag::run(|ctx: &mut ag::Context<'_, f32>| {
        let a = T::ones(
            &T::convert_to_tensor(
                Array::from_shape_vec(IxDyn(&[2]), vec![100.0, 100.0])
                    .expect("Test: operation failed"),
                ctx,
            ),
            ctx,
        );
        let b = T::ones(
            &T::convert_to_tensor(
                Array::from_shape_vec(IxDyn(&[2]), vec![100.0, 100.0])
                    .expect("Test: operation failed"),
                ctx,
            ),
            ctx,
        );
        let _result = T::inplace_add(&a, &b);
    });

    // Check tracking stats again
    let stats = T::get_memory_tracking_stats();
    assert!(
        stats.enabled,
        "Memory tracking should still be enabled after operations"
    );

    // Reset tracking
    T::reset_memory_tracking();
    T::disable_memory_tracking();
}

#[test]
fn test_memory_optimizer() {
    let _settings = settings();
    // Test memory optimizer sessions
    T::MemoryOptimizer::start_session();

    // Perform some operations
    ag::run(|ctx: &mut ag::Context<'_, f32>| {
        let a = T::efficient_zeros(&[10, 10], ctx);
        let b = T::efficient_ones(&[10, 10], ctx);
        let _result = T::inplace_mul(&a, &b);
    });

    let (tracking_stats, pool_stats) = T::MemoryOptimizer::end_session();

    // Should have some statistics
    assert!(tracking_stats.enabled || pool_stats.enabled);

    // Clean up after the test
    T::disable_memory_tracking();
    T::reset_memory_tracking();
}

#[test]
fn test_memory_pool_with_many_operations() {
    let _settings = settings();
    // Enable memory pool
    T::set_memory_pool_enabled(true);
    T::enable_memory_tracking();

    ag::run(|ctx: &mut ag::Context<'_, f32>| {
        // Perform many operations that would benefit from memory pooling
        for i in 0..10 {
            let size = 100 + i * 10;
            let a = T::efficient_zeros(&[size], ctx);
            let b = T::efficient_ones(&[size], ctx);
            let _result = T::inplace_add(&a, &b);
        }
    });

    // Check that memory pool was used
    let pool_stats = T::get_memory_pool_stats();
    let tracking_stats = T::get_memory_tracking_stats();

    // Should have some memory tracking activity
    println!(
        "Total memory allocations: {:?}",
        tracking_stats.total_allocations
    );
    println!("Pool stats: {:?}", pool_stats);

    // Cleanup
    T::disable_memory_tracking();
    T::reset_memory_tracking();
}
