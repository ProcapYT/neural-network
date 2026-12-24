import { NeuralNetwork } from "../src/network.js";

const network = NeuralNetwork.build("sigmoid", 2, 3, 2);

console.log(network.predict(1, 1));
network.train([[[1, 1], [0, 1]]], 100, 1);
console.log(network.predict(1, 1));
