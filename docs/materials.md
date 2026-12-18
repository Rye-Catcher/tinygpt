# A small reading and watching list

**For today** watch [But what is a neural network?](https://www.3blue1brown.com/lessons/neural-networks/)
by 3Blue1Brown. Follow a handwritten digit from pixels to ten output scores.
Then open [Lab 0](labs/00.md) and write some C. Save the rest for later.

## Watch as you build

Each 3Blue1Brown link includes the video and an illustrated lesson.
Pick one format. Try answering the question before moving on.

| When | Lesson | Question to take back to the code |
|---|---|---|
| Before [Lab 4](labs/04.md) | [Gradient descent](https://www.3blue1brown.com/lessons/gradient-descent/) | If the slope is negative, which way should the weight move? |
| Before [Lab 8](labs/08.md) | [Backpropagation, intuitively](https://www.3blue1brown.com/lessons/backpropagation/) | How can an output error tell a hidden neuron what to change? |
| During [Lab 11](labs/11.md), optional | [Backpropagation calculus](https://www.3blue1brown.com/lessons/backpropagation-calculus/) | Why do we add the contributions of multiple paths? |
| After [Lab 12](labs/12.md) | [Transformers, the tech behind LLMs](https://www.3blue1brown.com/lessons/gpt/) | What takes the place of the pixels and the ten output scores? |
| At [Milestone 4](../ROADMAP.md#4--choose-which-earlier-characters-matter) | [Attention in transformers](https://www.3blue1brown.com/lessons/attention/) | Which earlier characters should influence the next prediction? |

## Read when something feels mysterious

Michael Nielsen's free book *Neural Networks and Deep Learning* uses handwritten
digits throughout. The examples use Python. Read the pictures and equations,
then go back to the small C exercise. No Python setup is needed.

- **Labs 6–7.** [Chapter 1](https://neuralnetworksanddeeplearning.com/chap1.html).
  Read the sections on perceptrons and sigmoid neurons. Draw the bias as
  one extra input that is always 1.
- **Labs 8 and 11.** [Chapter 2](https://neuralnetworksanddeeplearning.com/chap2.html).
  Follow one path backward, then look at the equation for a hidden layer's error.
  Translate just one term into array indices.
- **Labs 10–12.** [Chapter 3](https://neuralnetworksanddeeplearning.com/chap3.html).
  Look for cross-entropy, softmax, and overfitting. Earlier chapters use a
  quadratic cost in places. These labs use cross-entropy, a sigmoid for a
  binary answer, tanh for hidden units and softmax for ten classes.

## Keep these open while coding

- [Beej’s Guide to C Programming](https://beej.us/guide/bgc/html/split/).
  Use the contents to find Arrays and Strings for Labs 0–2, Pointers for
  Labs 4 and 7, and File Input/Output for Lab 9. Try drawing the address
  of the first element of each row before indexing it.
- [MNIST dataset card](https://www.tensorflow.org/datasets/catalog/mnist).
  Check the 28 × 28 shape and the official split sizes. Our C program reads
  raw IDX files directly. TensorFlow is unnecessary.
- [The local math reference](01_bigram_theory.md). Sections 3–5 explain the
  exact loss and gradient used again in the digit classifier.

[Return to the course](../README.md)
