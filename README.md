# XOR Neural Network – from C++ to MQL4 to Java

## What is this?
A simple neural network that learns XOR (exclusive or).

- If the inputs are the same (0-0 or 1-1), it should output 0.
- If the inputs are different (0-1 or 1-0), it should output 1.

## Background
In 2024 I followed a [C++ tutorial](https://www.youtube.com/watch?v=sK9AbJ4P8ao) on building a neural network from scratch.
I was interested in machine learning, and it was a fun way to play around with the basics.

My main language at the time was MQL4, so as a challenge I ported it to that (`Neural Network.mq4`).
In 2026 I wanted to challenge myself in Java, so I ported it again.

## How the network works
The topology decides the number of layers and how many neurons each layer has. This one is 2-4-1:

1. Input: 2 neurons
2. Hidden: 4 neurons
3. Output: 1 neuron

The network makes a guess, compares it with the right answer, and adjusts its weights to get closer next time (backpropagation).

## How to run
Open the project in IntelliJ and run `Main`. Needs JDK 25 or later.

## Challenges in MQL4 (2024)
- No `std::vector` or nested containers, so I resized arrays by hand and wrapped the neurons in a struct.
- Arrays cannot be returned and local structs are copies, so data had to be passed by reference.
- No constructor arguments for objects in arrays and no `assert`, so I wrote `SetNum_Outputs()` and `Assert()`.

## From MQL4 to Java
- Structure: one file became five classes, and the `layerStruct` wrapper became a list of lists.
- References: MQL4 copied layers into local variables. Java uses references, so updates reach the real network.
- Constructor: each neuron now creates its own weights, without the `SetNum_Outputs()` workaround.
- Naming: dropped the C++ style `m_` prefix, so `m_layers` became `layers`.
