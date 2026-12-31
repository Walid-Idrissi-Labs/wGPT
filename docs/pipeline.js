// The parts of the model, in the order text passes through them.
// `takes` names the data part that a part is made from, and `gives` the one that an operation writes.

const LEARNED = ["unembedding", "mlp", "attention", "position", "embedding"];    // the parts with numbers to learn, in the order the blame reaches them

const PARTS = [
  { id: "text", name: "text", kind: "data",
    line: "the text going in",
    about: "A language model does one thing: it reads some text and guesses what comes next. This is the text it reads." },

  { id: "tokenizer", name: "tokenizer", kind: "operation", takes: "text", gives: "ids",
    line: "cuts the text into tokens",
    about: "Cuts the text into small pieces called tokens and gives each piece a number. The model never sees letters, only these numbers." },

  { id: "ids", name: "token ids", kind: "data",
    line: "the text as a list of numbers",
    about: "One number per token, in order. This list is what actually enters the model." },

  { id: "embedding", name: "embedding", kind: "operation", takes: "ids", gives: "vectors",
    line: "swaps each token for a vector",
    about: "A big lookup table with one row of numbers for every token the model knows. Each token id is swapped for its row, called a vector. Training is what fills this table with meaning." },

  { id: "position", name: "position", kind: "operation", gives: "vectors",
    line: "tells the model where each token sits",
    about: "A second lookup table, with one row for every place in a text. The row of its place is added to the row of each token. Without it the model could not tell \"pots\" from \"tops\" once it has read them: the same letters, and nothing to say in which order." },

  { id: "vectors", name: "vectors", kind: "data",
    line: "one vector per token",
    about: "One vector for each token, side by side. The blocks that follow read these vectors and add to them, so they carry more and more about the text." },

  { id: "norm", name: "layer norm", kind: "operation",
    line: "keeps the numbers in range",
    about: "Rescales each vector so its numbers stay in a comfortable range. It keeps training steady when many blocks are stacked." },

  { id: "attention", name: "attention", kind: "operation", takes: "vectors", gives: "vectors",
    line: "where each token looks back at those before it",
    about: "The only part where one token learns anything of another. Each looks back at the tokens before it, through several heads at once. A head looks for something of its own, and takes the most from the tokens that fit it best. What all the heads bring back is added to the vector of the token. So the model reads a text, and not just its last token." },

  { id: "mlp", name: "MLP", kind: "operation", takes: "vectors", gives: "vectors",
    line: "where each token thinks alone",
    about: "A token comes in as a vector, a list of numbers. A crowd of neurons, four times its size, reads it. Each one weighs all the numbers in its own way: if the result is above zero it fires, if not it stays silent. The ones that fire add to the vector. Every token goes through alone, but by now its vector holds something of the tokens before it too. The name is short for multilayer perceptron." },

  { id: "unembedding", name: "unembedding", kind: "operation", takes: "vectors", gives: "logits",
    line: "turns a vector into scores",
    about: "The embedding in reverse. It turns the final vector into one score for every token the model knows." },

  { id: "logits", name: "logits", kind: "data",
    line: "one score per possible token",
    about: "A raw score for every token the model knows. The higher the score, the more likely that token comes next." },

  { id: "softmax", name: "softmax", kind: "operation", takes: "logits", gives: "probabilities",
    line: "turns scores into probabilities",
    about: "Turns the scores into probabilities that add up to 1. A setting called temperature makes the choice safer or more adventurous." },

  { id: "probabilities", name: "probabilities", kind: "data",
    line: "how likely each token is to come next",
    about: "One bar per token the model knows. Before any training the bars are all about the same height. Training raises those of the tokens that really tend to come next." },

  { id: "next", name: "next token", kind: "data", takes: "probabilities",
    line: "one token is drawn, then it all runs again",
    about: "One token is drawn from the probabilities and added to the end of the text. Then the whole pipeline runs again on the longer text. That loop is how the model writes." },

  { id: "loss", name: "loss", kind: "training", takes: "probabilities",
    line: "how wrong the guess was",
    about: "During training we know the real next token. The loss is a single number saying how surprised the model was to see it." },

  { id: "backprop", name: "backprop", kind: "training", takes: "loss", learns: LEARNED,
    line: "traces the blame backwards",
    about: "Works backwards through every part to find how much each number in the model contributed to the loss." },

  { id: "optimizer", name: "optimizer", kind: "training", takes: "backprop", learns: LEARNED,
    line: "nudges every number a little",
    about: "Moves every number in the model a small step in the direction that lowers the loss. When there is too much blame at once it is cut down to a cap first, so that no step goes farther than its size says. Repeated many thousands of times, that is all learning is." },

  { id: "training", name: "training loop", kind: "training", takes: "text", learns: LEARNED, repeats: ["loss", "backprop", "optimizer"],
    line: "one small step, thousands of times",
    about: "One step of training is small: take some pieces of the stories, measure the loss, send the blame back, move every number a little. This part repeats that step thousands of times. Nobody tells the model any rule of English: what it knows, it picked up here." },
];

// What stands on the plate, left to right: [part id, thickness, height].
// Thin sheets are data on its way through. Thick blocks are operations.
const LINE = [
  ["text", 1.5, 0.3],
  ["tokenizer", 1.5, 2.4],
  ["ids", 0.14, 0.8],
  ["embedding", 2.0, 4.0],
  ["position", 0.8, 3.0],
  ["vectors", 0.14, 4.0],

  ["norm", 0.3, 4.0], ["attention", 1.6, 5.2], ["norm", 0.3, 4.0], ["mlp", 4.8, 5.6], ["vectors", 0.14, 4.0],   // block 1
  ["norm", 0.3, 4.0], ["attention", 1.6, 5.2], ["norm", 0.3, 4.0], ["mlp", 4.8, 5.6], ["vectors", 0.14, 4.0],   // block 2

  ["norm", 0.3, 4.0],
  ["unembedding", 2.0, 4.8],
  ["logits", 0.14, 5.0],
  ["softmax", 0.5, 5.0],
  ["probabilities", 0.5, 2.0],
  ["next", 0.8, 0.8],
];
