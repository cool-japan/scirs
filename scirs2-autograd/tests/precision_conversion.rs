//! `SciRS2Data::convert_precision_with_graph` keeps the values and the shape of each tensor.
//! In 0.6.7 the values of every tensor were replaced by 1, 2, 3, ...

use scirs2_autograd::integration::core::SciRS2Data;
use scirs2_autograd::tensor_ops as T;
use scirs2_autograd::Graph;
use scirs2_core::ndarray::{arr0, array};

#[test]
fn values_and_shapes_are_kept() {
    let source = Graph::<f32>::default();
    let target = Graph::<f64>::default();
    let matrix = T::convert_to_tensor(array![[0.5f32, -3.0, 8.0], [7.25, 0.0, -1.5]], &source);
    let data = SciRS2Data::<f32>::new()
        .add_tensor("matrix".to_string(), matrix)
        .add_tensor(
            "scalar".to_string(),
            T::convert_to_tensor(arr0(-4.5f32), &source),
        )
        .add_tensor(
            "computed".to_string(),
            T::matmul(matrix, T::transpose(matrix, &[1, 0])),
        );
    let converted = data
        .convert_precision_with_graph(&target)
        .expect("conversion");
    let value = |name: &str| {
        let tensor = converted.get_tensor(name).expect("tensor");
        tensor.eval(&target).expect("value")
    };
    assert_eq!(
        value("matrix"),
        array![[0.5f64, -3.0, 8.0], [7.25, 0.0, -1.5]].into_dyn()
    );
    assert_eq!(value("scalar"), arr0(-4.5f64).into_dyn());
    // [0.5, -3, 8] and [7.25, 0, -1.5]: the products of the rows
    assert_eq!(
        value("computed"),
        array![[73.25f64, -8.375], [-8.375, 54.8125]].into_dyn()
    );
}

#[test]
fn a_tensor_without_a_value_is_an_error() {
    let target = Graph::<f64>::default();
    scirs2_autograd::run::<f32, _, _>(|ctx| {
        for shape in [vec![2isize], vec![]] {
            let name = if shape.is_empty() { "scalar" } else { "pair" };
            let open = ctx.placeholder(name, &shape);
            let data = SciRS2Data::<f32>::new().add_tensor("x".to_string(), open);
            assert!(data.convert_precision_with_graph(&target).is_err());
        }
    });
}
