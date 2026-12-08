// The surface and chart of snippets/tsc_main/src/main.tsc (its sections 3 and 4), in Rust.
//
// Same names, same order, same shapes as the TSC program, for the
// comparison in the article's section 4. Build and run:
//
//   rustc -O chart.rs && ./chart
//
// It prints the chart lines of the TSC program's output.

use std::ops::Add;
use std::rc::Rc;

#[derive(Clone, Copy, Debug)]
struct Coord { x: f64, y: f64 }

#[derive(Clone, Copy, Debug)]
struct Ambient { x: f64, y: f64, z: f64 }

#[derive(Clone, Copy, Debug)]
struct Tangent { along_x: f64, along_y: f64 }

#[derive(Clone, Copy, Debug)]
struct Jet { value: f64, dx: f64, dy: f64, dxx: f64, dxy: f64, dyy: f64 }

fn square(x: f64) -> f64 { x * x }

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

// TSC: [Coord -> Jet]. In Rust each closure has its own unnamed type, so
// a height function that is stored, returned and shared needs a pointer
// to a trait object.
type Height = Rc<dyn Fn(Coord) -> Jet>;

// --- section 3, the surface -------------------------------------------------

fn bump(amplitude: f64, rate: f64, center: Coord) -> Height {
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

fn sum_heights(first: Height, second: Height) -> Height {
    Rc::new(move |p: Coord| first(p) + second(p))
}

// TSC defines terrain as a value. A Rust static cannot hold an Rc, so here
// it is a function that builds the closure each time it is called.
fn terrain() -> Height {
    sum_heights(
        bump(3.0, 0.3, Coord { x: 2.0, y: 1.0 }),
        bump(2.0, 0.2, Coord { x: -2.0, y: -2.0 }),
    )
}

// --- section 4, the chart ---------------------------------------------------

struct Chart {
    name: String,
    point: Box<dyn Fn(Coord) -> Ambient>,
    coords: Box<dyn Fn(Ambient) -> Coord>,
    push: Box<dyn Fn(Coord, Tangent) -> Ambient>,
}

fn graph_chart(height: Height) -> Chart {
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

fn main() {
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
