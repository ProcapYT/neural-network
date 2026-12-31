import { Connection, NeuralNetwork, Neuron } from "../src/network.js";

// neural network test 2 -> 3 -> 2
// input neurons
const x1 = new Neuron([], [], 0, "sigmoid", "input");
const x2 = new Neuron([], [], 0, "sigmoid", "input");

// hidden neurons
const h1 = new Neuron([], [], 0.1, "sigmoid", "hidden");
const h2 = new Neuron([], [], 0.2, "sigmoid", "hidden");
const h3 = new Neuron([], [], -0.1, "sigmoid", "hidden");

// output neurons
const y1 = new Neuron([], [], 0.1, "sigmoid", "output");
const y2 = new Neuron([], [], -0.2, "sigmoid", "output");

// input -> hidden connections
const x1h1 = new Connection(0.5, x1, h1);
const x2h1 = new Connection(0.2, x2, h1);
const x1h2 = new Connection(0.3, x1, h2);
const x2h2 = new Connection(0.8, x2, h2);
const x1h3 = new Connection(0.9, x1, h3);
const x2h3 = new Connection(0.4, x2, h3);

x1.connections = [x1h1, x1h2, x1h3];
x2.connections = [x2h1, x2h2, x2h3];

h1.backConnections = [x1h1, x2h1];
h2.backConnections = [x1h2, x2h2];
h3.backConnections = [x1h3, x2h3];

// hidden -> output connections
const h1y1 = new Connection(0.7, h1, y1);
const h2y1 = new Connection(0.1, h2, y1);
const h3y1 = new Connection(0.5, h3, y1);
const h1y2 = new Connection(0.2, h1, y2);
const h2y2 = new Connection(0.6, h2, y2);
const h3y2 = new Connection(0.3, h3, y2);

h1.connections = [h1y1, h1y2];
h2.connections = [h2y1, h2y2];
h3.connections = [h3y1, h3y2];

y1.backConnections = [h1y1, h2y1, h3y1];
y2.backConnections = [h1y2, h2y2, h3y2];

// build the neural network
const network = new NeuralNetwork([[x1, x2], [h1, h2, h3], [y1, y2]]);
console.log(network.predict(1, 1)); // should give [0.73997, 0.65477]
