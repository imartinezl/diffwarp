---
title: Glossary
description: The words that these pages use, each in a sentence or two of plain language.
---

The words that these pages use, in plain language and in alphabetical order. The lessons of [Learn](../../learn/what-is-a-warp/) introduce them one at a time.

## Alignment

Finding, for each signal of a set, the warp that brings its features (a peak, a step) to the same place as in the others.

## Autograd

The part of PyTorch that computes gradients by itself, from the operations that produced a result.

## Basis

The choice of what each parameter stands for. The same velocity fields can be described by their values at the vertices (`nodal_basis`) or by the steps between them (`step_basis`); the fields are the same, the numbers that describe them are not.

## Batch

Several warps computed together. Each row of the parameters is one warp.

## Cell

One of the pieces into which the interval is cut. Inside a cell the velocity field is a straight line.

## Closed form

A formula that gives the result exactly, to the rounding of the computer, as opposed to an approximation made of many small steps.

## CPA

Continuous piecewise-affine: a function made of straight pieces that join without jumps. The velocity fields of `CPAWarp` are of this kind.

## Derivative of a warp

How much the warp stretches the interval at a point: more than 1 where it stretches, less than 1 where it squeezes, and never zero or negative. The library returns its logarithm, which is positive where the warp stretches and negative where it squeezes.

## Diffeomorphism

A map that is smooth, has an inverse, and whose inverse is smooth too. It can be undone and it does not fold or tear. The flows of this library are diffeomorphisms.

## Flow

The map that takes every point to where a velocity field has carried it after a given time.

## Gradient

How a result changes when each parameter changes a little. Gradient descent uses it to improve the parameters step by step.

## Identity

The warp that moves nothing. In every family of this library it is the one with all parameters equal to zero.

## Increasing map

A map that keeps the order of the points: if one point is to the left of another, it still is after the map. Every warp of one dimension is an increasing map.

## Inverse

The map that undoes another one. For a flow it is the same flow run backwards in time.

## Jacobian determinant

The derivative of a warp, for maps of two or three dimensions: how much the map enlarges or shrinks a small area or volume around a point. It is positive when the map does not fold.

## Kernel

Here, a function that is compiled for the processor or the GPU and that follows one point from its start to its end. `gradient="kernel"` uses two of them in place of many tensor operations.

## Logarithmic axis

An axis on which every step multiplies by the same amount: 1, 10, 100, 1,000. It is used when the numbers of a chart differ by thousands of times.

## Numerical integration

Following a velocity field in many small steps (Euler, Runge-Kutta). It is approximate, and more steps make it more accurate and slower.

## Parameters

The numbers that choose one warp out of a family. In the code they are a tensor, often called `theta`, with one row per warp.

## Periodic

Said of a signal that repeats, and of a warp whose interval is a circle: a point that leaves through one end comes back through the other.

## Round trip

A map followed by its inverse. With an exact inverse every point comes back to where it started, up to the rounding of the computer. How far it ends from there is the round-trip error.

## Scaling and squaring

A common way of integrating a velocity field on the pixels of an image: the field is made very small, and the small map is composed with itself several times, each time doubling the time that it covers. It is fast and approximate.

## Signal

A sequence of values measured along an axis, usually time: a recording, a sensor reading, a time series. Warping a signal changes when things happen in it, not their values.

## Spline

A smooth curve made of simple pieces joined at knots. `RationalQuadraticWarp` is an increasing spline.

## Trajectory

The path of one point as time passes and the velocity field carries it.

## Velocity field

A rule that gives, at each place of the interval, how fast and in which direction a point there moves.

## Vertex

A point where two cells meet. A continuous piecewise-affine field is given by its velocity at each vertex.

## Warp

A map that moves the points of an axis without changing their order. Applied to a signal, it stretches some parts of it and squeezes others.
