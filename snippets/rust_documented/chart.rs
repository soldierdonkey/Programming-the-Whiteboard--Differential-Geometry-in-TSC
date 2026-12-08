// snippets/rust/chart.rs with every item documented, to set against
// snippets/tsc_chart_documented in the article's section 6. The code is
// chart.rs's; items are pub so that the missing_docs lint checks them and
// the doc examples (each compiled as its own crate) can use them. Build and
// run, then build it as a library and run the 6 doc examples against it:
//
//   rustc -O chart.rs && ./chart
//   rustc --crate-type=lib chart.rs && rustdoc --test chart.rs -L .

//! The surface and chart of tsc_main/src/main.tsc, cut down, in Rust.

#![deny(missing_docs)]

use std::ops::Add;
use std::rc::Rc;

/// A point of M, named by its coordinates in a chart.
#[derive(Clone, Copy, Debug)]
pub struct Coord {
    /// The first coordinate.
    pub x: f64,
    /// The second coordinate.
    pub y: f64,
}

/// A point or an arrow in R^3, the space M sits in.
#[derive(Clone, Copy, Debug)]
pub struct Ambient {
    /// The first coordinate.
    pub x: f64,
    /// The second coordinate.
    pub y: f64,
    /// The height.
    pub z: f64,
}

/// A tangent vector of M, in a chart's basis: `along_x` times d/dx plus
/// `along_y` times d/dy.
#[derive(Clone, Copy, Debug)]
pub struct Tangent {
    /// The component along d/dx.
    pub along_x: f64,
    /// The component along d/dy.
    pub along_y: f64,
}

/// The value of a height function at a point, with its first and second
/// partial derivatives there.
#[derive(Clone, Copy, Debug)]
pub struct Jet {
    /// The height.
    pub value: f64,
    /// The first derivative along x.
    pub dx: f64,
    /// The first derivative along y.
    pub dy: f64,
    /// The second derivative along x.
    pub dxx: f64,
    /// The mixed second derivative, along x and y.
    pub dxy: f64,
    /// The second derivative along y.
    pub dyy: f64,
}

/// Returns `x` squared, `x * x`.
///
/// # Arguments
///
/// * `x` - the number to square
///
/// # Examples
///
/// ```
/// assert_eq!(chart::square(3.0), 9.0);
/// ```
pub fn square(x: f64) -> f64 { x * x }

impl Add for Jet {
    type Output = Jet;
    fn add(self, b: Jet) -> Jet {
        Jet {
            value: self.value + b.value,
            dx: self.dx + b.dx,
            dy: self.dy + b.dy,
            dxx: self.dxx + b.dxx,
            dxy: self.dxy + b.dxy,
            dyy: self.dyy + b.dyy,
        }
    }
}

/// A height function: it takes a point to the height there, with its
/// derivatives. TSC writes it `[Coord -> Jet]`. In Rust each closure has its
/// own unnamed type, so a height function that is stored, returned and
/// shared needs a pointer to a trait object.
pub type Height = Rc<dyn Fn(Coord) -> Jet>;

// --- section 3, the surface -------------------------------------------------

/// Returns a Gaussian hill, as a height function with its derivatives: the
/// function that takes `p` to `amplitude * e^(-rate * |p - center|^2)`.
///
/// # Arguments
///
/// * `amplitude` - the height of the top
/// * `rate` - how fast the hill falls away; the larger, the narrower
/// * `center` - the coordinates of the top
///
/// # Examples
///
/// ```
/// use chart::{bump, Coord};
/// let top = Coord { x: 2.0, y: 1.0 };
/// assert_eq!(bump(3.0, 0.3, top)(top).value, 3.0);
/// ```
pub fn bump(amplitude: f64, rate: f64, center: Coord) -> Height {
    Rc::new(move |p: Coord| {
        let u = p.x - center.x;
        let w = p.y - center.y;
        let e = amplitude * (-rate * (square(u) + square(w))).exp();
        let two_k = 2.0 * rate;
        let four_k_squared = square(two_k);
        Jet {
            value: e,
            dx: -two_k * (u * e),
            dy: -two_k * (w * e),
            dxx: e * (four_k_squared * square(u) - two_k),
            dxy: e * (four_k_squared * (u * w)),
            dyy: e * (four_k_squared * square(w) - two_k),
        }
    })
}

/// Returns the sum of two height functions: the function that takes `p` to
/// `first(p) + second(p)`, with the derivatives added too.
///
/// # Arguments
///
/// * `first` - one height function
/// * `second` - the other
///
/// # Examples
///
/// ```
/// use chart::{sum_heights, terrain, Coord};
/// let origin = Coord { x: 0.0, y: 0.0 };
/// let twice = sum_heights(terrain(), terrain())(origin).value;
/// assert_eq!(twice, 2.0 * terrain()(origin).value);
/// ```
pub fn sum_heights(first: Height, second: Height) -> Height {
    Rc::new(move |p: Coord| first(p) + second(p))
}

/// Returns the height function f of M: a hill 3 high over (2, 1), and one 2
/// high over (-2, -2). TSC defines terrain as a value. A Rust static cannot
/// hold an Rc, so here it is a function that builds the closure each time
/// it is called.
///
/// # Examples
///
/// ```
/// use chart::{terrain, Coord};
/// assert!(terrain()(Coord { x: 2.0, y: 1.0 }).value > 3.0);
/// ```
pub fn terrain() -> Height {
    sum_heights(
        bump(3.0, 0.3, Coord { x: 2.0, y: 1.0 }),
        bump(2.0, 0.2, Coord { x: -2.0, y: -2.0 }),
    )
}

// --- section 4, the chart ---------------------------------------------------

/// A chart of M: it names each point of a part of M by two coordinates.
pub struct Chart {
    /// What the chart is called, for printing.
    pub name: String,
    /// The point of M with the given coordinates.
    pub point: Box<dyn Fn(Coord) -> Ambient>,
    /// The coordinates of a point of M.
    pub coords: Box<dyn Fn(Ambient) -> Coord>,
    /// The chart's differential: the arrow in R^3 that a tangent vector at
    /// the given point stands for.
    pub push: Box<dyn Fn(Coord, Tangent) -> Ambient>,
}

/// Returns the chart of a graph surface that names each point by the point
/// of the plane straight below it: the chart that names
/// `(x, y, height(x, y))` by `(x, y)`.
///
/// # Arguments
///
/// * `height` - the height function whose graph is the surface
///
/// # Examples
///
/// ```
/// use chart::{graph_chart, terrain, Coord};
/// let chart = graph_chart(terrain());
/// let back = (chart.coords)((chart.point)(Coord { x: 1.0, y: 2.0 }));
/// assert_eq!((back.x, back.y), (1.0, 2.0));
/// ```
pub fn graph_chart(height: Height) -> Chart {
    // point and push both use height, and each move closure takes what it
    // captures, so push gets its own handle to the same function.
    let height_for_push = Rc::clone(&height);
    Chart {
        name: "the graph chart".to_string(),
        point: Box::new(move |p: Coord| Ambient { x: p.x, y: p.y, z: height(p).value }),
        coords: Box::new(|q: Ambient| Coord { x: q.x, y: q.y }),
        push: Box::new(move |p: Coord, v: Tangent| {
            let j = height_for_push(p);
            Ambient {
                x: v.along_x,
                y: v.along_y,
                z: j.dx * v.along_x + j.dy * v.along_y,
            }
        }),
    }
}

/// Prints the chart's point, coordinates and differential at (1, 0):
///
/// ```text
/// chart: the graph chart
/// (1, 0) names the point (1.0, 0.0, 1.7949820647107468)
/// whose coordinates are (1.0, 0.0)
/// d/dx is the arrow (1.0, 0.0, 0.809604357254846) in R^3
/// ```
///
/// # Examples
///
/// ```
/// chart::main();
/// ```
pub fn main() {
    let chart = graph_chart(terrain());
    let p = Coord { x: 1.0, y: 0.0 };

    println!("chart: {}", chart.name);
    let q = (chart.point)(p);
    println!("(1, 0) names the point ({:?}, {:?}, {:?})", q.x, q.y, q.z);
    let back = (chart.coords)(q);
    println!("whose coordinates are ({:?}, {:?})", back.x, back.y);
    let east = Tangent { along_x: 1.0, along_y: 0.0 };
    let arrow = (chart.push)(p, east);
    println!("d/dx is the arrow ({:?}, {:?}, {:?}) in R^3", arrow.x, arrow.y, arrow.z);
}
