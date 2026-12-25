use ark_ff::{ Fp64, MontBackend, MontConfig, PrimeField, UniformRand};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::rngs::OsRng;

#[derive(MontConfig)]
#[modulus = "2305843009213693951"]
#[generator = "7"]
struct FConfig;
type F = Fp64<MontBackend<FConfig, 1>>;
fn read(value: u64) -> F { F::from(value) }
fn write(value: F) -> u64 { value.into_bigint().0[0] }

#[pyfunction]
fn share(values: Vec<i64>) -> PyResult<Vec<Vec<u64>>> {
    if values.len() != 512 { return Err(PyValueError::new_err("Expected 512 sketch coordinates")); }
    let mut output = vec![Vec::with_capacity(512); 3];
    let mut rng = OsRng;
    for value in values {
        let secret = if value < 0 { -F::from(value.unsigned_abs()) } else { F::from(value as u64) };
        let slope = F::rand(&mut rng);
        for member in 0..3 { output[member].push(write(secret + slope * F::from((member + 1) as u64))); }
    }
    Ok(output)
}

#[pyfunction]
fn reconstruct(first: u64, second: u64) -> u64 { write(read(first) * F::from(2u64) - read(second)) }

#[pyfunction]
fn local_distances(shares: Vec<Vec<u64>>) -> PyResult<Vec<u64>> {
    if shares.len() != 10 || shares.iter().any(|row| row.len() != 512) { return Err(PyValueError::new_err("Expected ten client shares")); }
    let mut output = Vec::with_capacity(45);
    for left in 0..10 {
        for right in (left + 1)..10 {
            let mut distance = F::from(0u64);
            for coordinate in 0..512 { let delta = read(shares[left][coordinate]) - read(shares[right][coordinate]); distance += delta * delta; }
            output.push(write(distance));
        }
    }
    Ok(output)
}

#[pyfunction]
fn reshare(values: Vec<u64>) -> PyResult<Vec<Vec<u64>>> {
    if values.len() != 45 { return Err(PyValueError::new_err("Expected 45 pair distances")); }
    let mut output = vec![Vec::with_capacity(45); 3];
    let mut rng = OsRng;
    for value in values {
        let slope = F::rand(&mut rng);
        for member in 0..3 { output[member].push(write(read(value) + slope * F::from((member + 1) as u64))); }
    }
    Ok(output)
}

#[pyfunction]
fn reduce(incoming: Vec<Vec<u64>>) -> PyResult<Vec<u64>> {
    if incoming.len() != 3 || incoming.iter().any(|row| row.len() != 45) { return Err(PyValueError::new_err("Expected three re-sharing vectors")); }
    Ok((0..45).map(|pair| write(F::from(3u64) * read(incoming[0][pair]) - F::from(3u64) * read(incoming[1][pair]) + read(incoming[2][pair]))).collect())
}

#[pyfunction]
fn reconstruct_distances(first: Vec<u64>, second: Vec<u64>, third: Vec<u64>) -> PyResult<Vec<u64>> {
    if first.len() != 45 || second.len() != 45 || third.len() != 45 { return Err(PyValueError::new_err("Expected 45 reduced shares")); }
    let mut output = Vec::with_capacity(45);
    for pair in 0..45 {
        let a = read(first[pair]); let b = read(second[pair]); let c = read(third[pair]);
        if c != b + b - a { return Err(PyValueError::new_err("Inconsistent distance shares")); }
        output.push(write(a + a - b));
    }
    Ok(output)
}

#[pymodule]
fn aqfl_committee(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(share, module)?)?;
    module.add_function(wrap_pyfunction!(reconstruct, module)?)?;
    module.add_function(wrap_pyfunction!(local_distances, module)?)?;
    module.add_function(wrap_pyfunction!(reshare, module)?)?;
    module.add_function(wrap_pyfunction!(reduce, module)?)?;
    module.add_function(wrap_pyfunction!(reconstruct_distances, module)?)?;
    Ok(())
}
