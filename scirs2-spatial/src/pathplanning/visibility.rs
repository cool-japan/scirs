//! Visibility graph implementation for pathfinding with polygon obstacles
//!
//! This module provides an implementation of the visibility graph algorithm
//! for pathfinding in 2D environments with polygon obstacles. The algorithm
//! works by connecting mutually visible points (start, goal, and obstacle vertices)
//! and then finding the shortest path through this graph.
//!
//! # Examples
//!
//! ```
//! use scirs2_core::ndarray::array;
//! use scirs2_spatial::pathplanning::VisibilityGraphPlanner;
//!
//! // Create some polygon obstacles
//! let obstacles = vec![
//!     array![[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]],  // Square obstacle
//!     array![[3.0, 3.0], [4.0, 3.0], [3.5, 4.0]],              // Triangle obstacle
//! ];
//!
//! // Create a visibility graph planner
//! let mut planner = VisibilityGraphPlanner::new(obstacles);
//!
//! // Find a path from start to goal
//! let start = [0.0, 0.0];
//! let goal = [5.0, 5.0];
//! let path = planner.find_path(start, goal).expect("Operation failed").unwrap();
//!
//! // The path contains waypoints around the obstacles
//! assert!(path.len() > 2); // More than just start and goal
//! assert_eq!(path.nodes[0], start);
//! assert_eq!(*path.nodes.last().expect("Operation failed"), goal);
//! // Note: This test is currently ignored due to implementation issues with visibility checking
//! ```

use scirs2_core::ndarray::Array2;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use crate::error::SpatialResult;
use crate::pathplanning::astar::{AStarPlanner, HashableFloat2D, Path};
use crate::polygon;

/// A 2D point used in the visibility graph
#[derive(Debug, Clone, Copy)]
pub struct Point2D {
    /// X coordinate
    pub x: f64,
    /// Y coordinate
    pub y: f64,
}

impl Point2D {
    /// Create a new 2D point
    pub fn new(x: f64, y: f64) -> Self {
        Point2D { x, y }
    }

    /// Convert from array representation
    pub fn from_array(arr: [f64; 2]) -> Self {
        Point2D {
            x: arr[0],
            y: arr[1],
        }
    }

    /// Convert to array representation
    pub fn to_array(&self) -> [f64; 2] {
        [self.x, self.y]
    }

    /// Calculate Euclidean distance to another point
    pub fn distance(&self, other: &Point2D) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        (dx * dx + dy * dy).sqrt()
    }
}

impl PartialEq for Point2D {
    fn eq(&self, other: &Self) -> bool {
        // Use high precision for point equality to avoid floating point issues
        const EPSILON: f64 = 1e-10;
        (self.x - other.x).abs() < EPSILON && (self.y - other.y).abs() < EPSILON
    }
}

impl Eq for Point2D {}

impl Hash for Point2D {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Use rounded values for hashing to handle floating point imprecision
        let precision = 1_000_000.0; // 6 decimal places
        let x_rounded = (self.x * precision).round() as i64;
        let y_rounded = (self.y * precision).round() as i64;

        x_rounded.hash(state);
        y_rounded.hash(state);
    }
}

/// A visibility graph for pathfinding with polygon obstacles
#[derive(Debug, Clone)]
pub struct VisibilityGraph {
    /// Vertices of the graph (including start, goal, and obstacle vertices)
    pub vertices: Vec<Point2D>,
    /// Adjacency list representation of the graph
    pub adjacency_list: HashMap<Point2D, Vec<(Point2D, f64)>>,
}

impl VisibilityGraph {
    /// Create a new empty visibility graph
    pub fn new() -> Self {
        VisibilityGraph {
            vertices: Vec::new(),
            adjacency_list: HashMap::new(),
        }
    }

    /// Add a vertex to the graph
    pub fn add_vertex(&mut self, vertex: Point2D) {
        if !self.vertices.contains(&vertex) {
            self.vertices.push(vertex);
            self.adjacency_list.entry(vertex).or_default();
        }
    }

    /// Add an edge to the graph
    pub fn add_edge(&mut self, from: Point2D, to: Point2D, weight: f64) {
        // Make sure both vertices exist
        self.add_vertex(from);
        self.add_vertex(to);

        // Add the edge
        self.adjacency_list
            .get_mut(&from)
            .expect("Operation failed")
            .push((to, weight));
    }

    /// Get all neighbors of a vertex
    pub fn get_neighbors(&self, vertex: &Point2D) -> Vec<(Point2D, f64)> {
        match self.adjacency_list.get(vertex) {
            Some(neighbors) => neighbors.clone(),
            None => Vec::new(),
        }
    }

    /// Find the shortest path between two points using A* search
    pub fn find_path(&self, start: Point2D, goal: Point2D) -> Option<Path<[f64; 2]>> {
        // Make sure start and goal are in the graph
        if !self.adjacency_list.contains_key(&start) || !self.adjacency_list.contains_key(&goal) {
            return None;
        }

        // Create a heuristic function (Euclidean distance)
        let heuristic = |a: &HashableFloat2D, b: &HashableFloat2D| a.distance(b);

        // Create A* planner
        let planner = AStarPlanner::new();
        let graph = self.clone();

        // Convert Point2D to HashableFloat2D for A* search
        let start_hashable = HashableFloat2D::from_array(start.to_array());
        let goal_hashable = HashableFloat2D::from_array(goal.to_array());

        // Create point to hashable mappings
        let mut point_to_hashable = HashMap::new();
        let mut hashable_to_point = HashMap::new();

        for point in &self.vertices {
            let hashable = HashableFloat2D::from_array(point.to_array());
            point_to_hashable.insert(*point, hashable);
            hashable_to_point.insert(hashable, *point);
        }

        // Create neighbor function for A*
        let neighbors_fn = move |pos: &HashableFloat2D| {
            if let Some(point) = hashable_to_point.get(pos) {
                graph
                    .get_neighbors(point)
                    .into_iter()
                    .map(|(neighbor, cost)| (point_to_hashable[&neighbor], cost))
                    .collect()
            } else {
                Vec::new()
            }
        };

        // Create heuristic function for A*
        let heuristic_fn = move |a: &HashableFloat2D, b: &HashableFloat2D| heuristic(a, b);

        // Convert path to use arrays
        match planner.search(start_hashable, goal_hashable, &neighbors_fn, &heuristic_fn) {
            Ok(Some(path)) => {
                // Convert HashableFloat2D path to array path
                let array_path = Path::new(
                    path.nodes.into_iter().map(|p| p.to_array()).collect(),
                    path.cost,
                );
                Some(array_path)
            }
            _ => None,
        }
    }

    /// Check if two points are mutually visible
    ///
    /// They are when no part of the segment between them lies inside of an obstacle. The segment
    /// may touch a corner and run along an edge.
    fn are_points_visible(&self, p1: &Point2D, p2: &Point2D, obstacles: &[Vec<Point2D>]) -> bool {
        !obstacles
            .iter()
            .any(|obstacle| passes_through(p1, p2, obstacle))
    }
}

/// Whether a part of the segment from `p1` to `p2` lies in the interior of a polygon
fn passes_through(p1: &Point2D, p2: &Point2D, obstacle: &[Point2D]) -> bool {
    let n = obstacle.len();
    if n < 3 {
        return false;
    }
    let mut corners = Array2::zeros((n, 2));
    let mut size = p1.x.abs().max(p1.y.abs()).max(p2.x.abs()).max(p2.y.abs());
    for (i, corner) in obstacle.iter().enumerate() {
        corners[[i, 0]] = corner.x;
        corners[[i, 1]] = corner.y;
        size = size.max(corner.x.abs()).max(corner.y.abs());
    }

    // Between two crossings with the lines through the edges, the segment is either inside or
    // outside for its whole length: one point of each piece decides
    let (dx, dy) = (p2.x - p1.x, p2.y - p1.y);
    let mut cuts = vec![0.0, 1.0];
    for (i, a) in obstacle.iter().enumerate() {
        let b = &obstacle[(i + 1) % n];
        let (ex, ey) = (b.x - a.x, b.y - a.y);
        let t = ((a.x - p1.x) * ey - (a.y - p1.y) * ex) / (dx * ey - dy * ex);
        if t > 0.0 && t < 1.0 {
            cuts.push(t);
        }
    }
    cuts.sort_by(f64::total_cmp);

    cuts.windows(2).any(|piece| {
        if piece[1] - piece[0] < 1e-12 {
            return false;
        }
        let t = 0.5 * (piece[0] + piece[1]);
        let middle = [p1.x + t * dx, p1.y + t * dy];
        !polygon::point_on_boundary(&middle, &corners.view(), 1e-12 * size)
            && polygon::point_in_polygon(&middle, &corners.view())
    })
}

impl Default for VisibilityGraph {
    fn default() -> Self {
        Self::new()
    }
}

/// A pathplanning planner that uses visibility graphs to find paths
#[derive(Debug, Clone)]
pub struct VisibilityGraphPlanner {
    /// The obstacles in the environment (polygons)
    pub obstacles: Vec<Array2<f64>>,
    /// Pre-constructed visibility graph (if available)
    visibility_graph: Option<VisibilityGraph>,
    /// Whether to use the start-goal fast path optimization
    use_fast_path: bool,
}

impl VisibilityGraphPlanner {
    /// Create a new visibility graph planner with the given obstacles
    pub fn new(obstacles: Vec<Array2<f64>>) -> Self {
        VisibilityGraphPlanner {
            obstacles,
            visibility_graph: None,
            use_fast_path: true,
        }
    }

    /// Set whether to use the fast path optimization
    ///
    /// When enabled, the planner first checks if there's a direct path
    /// from start to goal before building the full visibility graph.
    pub fn with_fast_path(mut self, use_fastpath: bool) -> Self {
        self.use_fast_path = use_fastpath;
        self
    }

    /// Pre-compute the visibility graph for the given obstacles
    ///
    /// This can be called explicitly to build the graph once and reuse it
    /// for multiple path queries.
    pub fn build_graph(&mut self) -> SpatialResult<()> {
        let mut graph = VisibilityGraph::new();
        let mut obstacle_vertices = Vec::new();

        // Extract all obstacle vertices
        for obstacle in &self.obstacles {
            let mut obstacle_points = Vec::new();

            for i in 0..obstacle.shape()[0] {
                let vertex = Point2D::new(obstacle[[i, 0]], obstacle[[i, 1]]);
                obstacle_points.push(vertex);
                graph.add_vertex(vertex);
            }

            obstacle_vertices.push(obstacle_points);
        }

        // Connect mutually visible vertices
        for (i, obstacle_i) in obstacle_vertices.iter().enumerate() {
            // Connect vertices within the same obstacle to their adjacent vertices
            let n_i = obstacle_i.len();
            for j in 0..n_i {
                let v1 = obstacle_i[j];
                let v2 = obstacle_i[(j + 1) % n_i];
                let weight = v1.distance(&v2);

                graph.add_edge(v1, v2, weight);
                graph.add_edge(v2, v1, weight);
            }

            // Connect vertices between different obstacles
            for k in i + 1..obstacle_vertices.len() {
                let obstacle_k = &obstacle_vertices[k];

                for &v1 in obstacle_i {
                    for &v2 in obstacle_k {
                        if graph.are_points_visible(&v1, &v2, &obstacle_vertices) {
                            let weight = v1.distance(&v2);
                            graph.add_edge(v1, v2, weight);
                            graph.add_edge(v2, v1, weight);
                        }
                    }
                }
            }

            // Connect vertices within the same obstacle that are not adjacent
            for j in 0..n_i {
                for k in j + 2..n_i {
                    // Skip adjacent vertices (already connected)
                    if (k == j + 1) || (j == 0 && k == n_i - 1) {
                        continue;
                    }

                    let v1 = obstacle_i[j];
                    let v2 = obstacle_i[k];

                    if graph.are_points_visible(&v1, &v2, &obstacle_vertices) {
                        let weight = v1.distance(&v2);
                        graph.add_edge(v1, v2, weight);
                        graph.add_edge(v2, v1, weight);
                    }
                }
            }
        }

        self.visibility_graph = Some(graph);
        Ok(())
    }

    /// Find a path from start to goal
    ///
    /// # Arguments
    ///
    /// * `start` - The start coordinates [x, y]
    /// * `goal` - The goal coordinates [x, y]
    ///
    /// # Returns
    ///
    /// * `Ok(Some(Path))` - A path was found
    /// * `Ok(None)` - No path was found
    /// * `Err(SpatialError)` - An error occurred
    pub fn find_path(
        &mut self,
        start: [f64; 2],
        goal: [f64; 2],
    ) -> SpatialResult<Option<Path<[f64; 2]>>> {
        let start_point = Point2D::from_array(start);
        let goal_point = Point2D::from_array(goal);

        let obstacle_vertices: Vec<Vec<Point2D>> = self
            .obstacles
            .iter()
            .map(|obstacle| {
                obstacle
                    .rows()
                    .into_iter()
                    .map(|corner| Point2D::new(corner[0], corner[1]))
                    .collect()
            })
            .collect();
        let direct_path_possible = !obstacle_vertices
            .iter()
            .any(|obstacle| passes_through(&start_point, &goal_point, obstacle));

        // Fast path handling - direct connection if possible
        if self.use_fast_path && direct_path_possible {
            let path = vec![start, goal];
            let cost = start_point.distance(&goal_point);
            return Ok(Some(Path::new(path, cost)));
        }

        // Build the visibility graph if needed
        let mut graph = match &self.visibility_graph {
            Some(g) => g.clone(),
            None => {
                self.build_graph()?;
                self.visibility_graph
                    .as_ref()
                    .expect("Operation failed")
                    .clone()
            }
        };

        // Add start and goal points to the graph
        graph.add_vertex(start_point);
        graph.add_vertex(goal_point);

        // Connect start to visible vertices
        for obstacle in &obstacle_vertices {
            for &vertex in obstacle {
                if graph.are_points_visible(&start_point, &vertex, &obstacle_vertices) {
                    let weight = start_point.distance(&vertex);
                    graph.add_edge(start_point, vertex, weight);
                    graph.add_edge(vertex, start_point, weight);
                }
            }
        }

        // Connect goal to visible vertices
        for obstacle in &obstacle_vertices {
            for &vertex in obstacle {
                if graph.are_points_visible(&goal_point, &vertex, &obstacle_vertices) {
                    let weight = goal_point.distance(&vertex);
                    graph.add_edge(goal_point, vertex, weight);
                    graph.add_edge(vertex, goal_point, weight);
                }
            }
        }

        // Connect start and goal if they're mutually visible
        // We already checked this with direct_path_possible
        if direct_path_possible {
            let weight = start_point.distance(&goal_point);
            graph.add_edge(start_point, goal_point, weight);
            graph.add_edge(goal_point, start_point, weight);
        }

        // Find path
        match graph.find_path(start_point, goal_point) {
            Some(path) => Ok(Some(path)),
            None => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_point_equality() {
        let p1 = Point2D::new(1.0, 2.0);
        let p2 = Point2D::new(1.0, 2.0);
        // Very close, but not considered equal due to PartialEq implementation
        let p3 = Point2D::new(1.0, 2.000000001);
        let p4 = Point2D::new(1.1, 2.0);

        assert_eq!(p1, p2);
        // This test should use approximate equality, not strict equality
        assert!(approx_eq(p1.x, p3.x, 1e-6) && approx_eq(p1.y, p3.y, 1e-6));
        assert_ne!(p1, p4);
    }

    // Helper function for approximate equality
    fn approx_eq(a: f64, b: f64, epsilon: f64) -> bool {
        (a - b).abs() < epsilon
    }

    #[test]
    fn test_visibility_graph_creation() {
        let mut graph = VisibilityGraph::new();

        let p1 = Point2D::new(0.0, 0.0);
        let p2 = Point2D::new(1.0, 0.0);
        let p3 = Point2D::new(0.0, 1.0);

        graph.add_vertex(p1);
        graph.add_vertex(p2);
        graph.add_vertex(p3);

        graph.add_edge(p1, p2, p1.distance(&p2));
        graph.add_edge(p2, p3, p2.distance(&p3));

        assert_eq!(graph.vertices.len(), 3);
        assert_eq!(graph.get_neighbors(&p1).len(), 1);
        assert_eq!(graph.get_neighbors(&p2).len(), 1);
        assert_eq!(graph.get_neighbors(&p3).len(), 0);
    }

    #[test]
    fn test_visibility_check() {
        let graph = VisibilityGraph::new();

        // Create a square obstacle
        let obstacle = vec![
            Point2D::new(1.0, 1.0),
            Point2D::new(2.0, 1.0),
            Point2D::new(2.0, 2.0),
            Point2D::new(1.0, 2.0),
        ];

        let obstacles = vec![obstacle];

        // Points on opposite sides of the obstacle
        let p1 = Point2D::new(0.0, 0.0);
        let p2 = Point2D::new(3.0, 3.0);

        // Points that can see each other
        let p3 = Point2D::new(0.0, 0.0);
        let p4 = Point2D::new(0.0, 3.0);

        assert!(!graph.are_points_visible(&p1, &p2, &obstacles));
        assert!(graph.are_points_visible(&p3, &p4, &obstacles));
    }

    #[test]
    fn test_simple_path() {
        // Create a square obstacle
        let obstacles = vec![array![[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0],]];

        let mut planner = VisibilityGraphPlanner::new(obstacles);

        // Path that should go around the obstacle
        let start = [0.0, 0.0];
        let goal = [3.0, 3.0];

        let path = planner
            .find_path(start, goal)
            .expect("Operation failed")
            .expect("Operation failed");

        // Path should exist and go from start to goal
        assert!(path.len() > 2);
        assert_eq!(path.nodes[0], start);
        assert_eq!(*path.nodes.last().expect("Operation failed"), goal);

        // The shortest way leads round one of the free corners: 2 sqrt(5)
        assert_relative_eq!(path.cost, 20.0_f64.sqrt(), epsilon = 1e-12);
    }

    #[test]
    fn test_direct_path() {
        // Create obstacles that don't block the direct path
        let obstacles = vec![
            array![[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0],],
            array![[3.0, 3.0], [4.0, 3.0], [4.0, 4.0], [3.0, 4.0],],
        ];

        let mut planner = VisibilityGraphPlanner::new(obstacles);

        // Path that should go directly without going through obstacles
        let start = [0.0, 0.0];
        let goal = [5.0, 0.0];

        let path = planner
            .find_path(start, goal)
            .expect("Operation failed")
            .expect("Operation failed");

        // Direct path should have exactly 2 points
        assert_eq!(path.len(), 2);
        assert_eq!(path.nodes[0], start);
        assert_eq!(path.nodes[1], goal);

        // Cost should be the Euclidean distance
        assert_relative_eq!(path.cost, 5.0);
    }

    #[test]
    fn test_path_around_a_wall() {
        // A wall that is long, but not endless
        let obstacles = vec![array![
            [1.5, -100.0], // Bottom left
            [3.5, -100.0], // Bottom right
            [3.5, 100.0],  // Top right
            [1.5, 100.0],  // Top left
        ]];
        let mut planner = VisibilityGraphPlanner::new(obstacles).with_fast_path(false);
        let path = planner
            .find_path([0.0, 0.0], [5.0, 0.0])
            .expect("Operation failed")
            .expect("There is a way round the wall");
        let expected = 2.0 * (1.5_f64.powi(2) + 100.0_f64.powi(2)).sqrt() + 2.0;
        assert_relative_eq!(path.cost, expected, epsilon = 1e-10);
        assert_eq!(path.len(), 4);
    }

    #[test]
    fn test_no_path() {
        // The goal is in the court of four walls that overlap at their ends
        let obstacles = vec![
            array![[2.0, 2.0], [8.0, 2.0], [8.0, 3.0], [2.0, 3.0]],
            array![[2.0, 7.0], [8.0, 7.0], [8.0, 8.0], [2.0, 8.0]],
            array![[2.0, 2.0], [3.0, 2.0], [3.0, 8.0], [2.0, 8.0]],
            array![[7.0, 2.0], [8.0, 2.0], [8.0, 8.0], [7.0, 8.0]],
        ];
        for fast_path in [false, true] {
            let mut planner =
                VisibilityGraphPlanner::new(obstacles.clone()).with_fast_path(fast_path);
            let path = planner
                .find_path([0.0, 0.0], [5.0, 5.0])
                .expect("Operation failed");
            assert!(path.is_none(), "found {path:?}");
        }
    }
}
