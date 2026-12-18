export type ActivationFunction = "relu" | "leaky relu" | "elu" | "tanh" | "sigmoid" | "softplus" | "silu" | "softsign" | "none";
export type NeuronType = "input" | "hidden" | "output";

export class Neuron {
    connections: Array<Connection>; // Stores the connections forwards (this is the fromNeuron)
    backConnections: Array<Connection>; // Stores the connections backwards (this is the toNeuron)
    bias: number;
    activationFunction: ActivationFunction;
    neuronType: NeuronType;
    value: number = 0;

    constructor(connections: Array<Connection>, backConnections: Array<Connection>, bias: number, activationFunction: ActivationFunction, neuronType: NeuronType) {
        this.connections = connections;
        this.backConnections = backConnections;
        this.bias = bias;
        this.activationFunction = activationFunction;
        this.neuronType = neuronType;
    }

    // Adds the bias and applies the activation funcion
    activate() {
        this.value += this.bias;

        switch (this.activationFunction) {
            case "relu":
                this.value = this.value < 0 ? 0 : this.value;
                break;
            case "leaky relu":
                this.value = Math.max(0.01 * this.value, this.value);
                break;
            case "elu":
                this.value = this.value > 0 ? this.value : Math.exp(this.value) - 1;
                break;
            case "tanh":
                this.value = Math.tanh(this.value);
                break;
            case "sigmoid":
                this.value = 1 / (1 + Math.exp(-this.value));
                break;
            case "softplus":
                this.value = Math.log(1 + Math.exp(this.value));
                break;
            case "silu":
                this.value = this.value / (1 + Math.exp(-this.value));
                break;
            case "softsign":
                this.value = this.value / (1 + Math.abs(this.value));
                break;
            // "none" does nothing so skip it
        }
    }

    // Returns the value of f'(z), f(z) being the activation function of this neuron
    getActivationDerivative(z: number): number {
        switch (this.activationFunction) {
            case "relu":
                return z > 0 ? 1 : 0;
            case "leaky relu":
                return z > 0 ? 1 : 0.01;
            case "elu":
                return z > 0 ? 1 : Math.exp(z);
            case "tanh": {
                const a = Math.tanh(z);
                return 1 - a * a;
            }
            case "sigmoid": {
                const a = 1 / (1 + Math.exp(-z));
                return a * (1 - a);
            }
            case "softplus":
                return 1 / (1 + Math.exp(-z));
            case "silu": {
                const s = 1 / (1 + Math.exp(-z));
                return s + z * s * (1 - s);
            }
            case "softsign":
                return 1 / Math.pow(1 + Math.abs(z), 2);
            case "none":
                return 1;
        }
    }

    // Propagates the current value to all connected neurons forwards
    propagate() {
        for (const conn of this.connections) {
            conn.toNeuron.value += this.value * conn.weight;
        }
    }

    // Calculates the value in the current neuron from the previous ones (still necessary to activate the neuron after)
    calculate() {
        for (const conn of this.backConnections) {
            this.value += conn.fromNeuron.value * conn.weight;
        }
    }

    // Frees the stored value in this neuron
    free() {
        this.value = 0;
    }
}

export class Connection {
    weight: number;
    fromNeuron: Neuron;
    toNeuron: Neuron;

    constructor(weight: number, fromNeuron: Neuron, toNeuron: Neuron) {
        this.weight = weight;
        this.fromNeuron = fromNeuron;
        this.toNeuron = toNeuron;
    }
}

export class NeuralNetwork {
    layers: Array<Array<Neuron>>;

    constructor(layers: Array<Array<Neuron>>) {
        this.layers = layers;
    }

    // Runs the entire network and returns an array with the output values in order
    predict(...inputs: Array<number>): Array<number> {
        const inputNeurons = this.layers[0];
        const outputNeurons = this.layers[this.layers.length - 1];

        if (inputNeurons.length == 0) {
            throw new Error("[Neural Network] Unfinished construction, no input neurons were provided");
        }

        if (outputNeurons.length == 0) {
            throw new Error("[Neural Network] Unfinished construction, no output neurons were provided");
        }

        if (inputNeurons.length != inputs.length) {
            throw new Error(`[Neural Network] Inputs list should have the same length as input neurons there are, expected ${inputNeurons.length}, found ${inputs.length}`);
        }

        for (let i = 0; i < inputs.length; i++) {
            inputNeurons[i].value = inputs[i];
            inputNeurons[i].propagate();
        }

        let lastNeuron: Neuron = inputNeurons[0];

        while (lastNeuron.neuronType != "output") {
            for (let i = 0; i < lastNeuron.connections.length; i++) {
                const neuron = lastNeuron.connections[i].toNeuron;
                neuron.activate();
                neuron.propagate();

                // Only free neurons in hidden layers
                if (neuron.neuronType == "hidden") {
                    neuron.free();
                }
            }

            lastNeuron = lastNeuron.connections[0].toNeuron; // go to next layer
        }

        const outputs: Array<number> = [];
        for (let i = 0; i < outputNeurons.length; i++) {
            outputs.push(outputNeurons[i].value);
            outputNeurons[i].free();
        }

        return outputs;
    }

    // Builds an untrained network from the number of neurons in each layer
    static build(activationFunction: ActivationFunction, ...layerStructure: Array<number>) {
        if (layerStructure.length < 2) {
            throw new Error("[Neural Network Build] there must be at least one layer of input and one of output to be able to build the network");
        }

        const neurons: Array<Array<Neuron>> = [];

        // Generate all of the neurons (none of them are connected yet)
        for (let i = 0; i < layerStructure.length; i++) {
            neurons.push([]);

            for (let j = 0; j < layerStructure[i]; j++) {
                const neuron = new Neuron([], [], 0, activationFunction, i == 0 ? "input" : i == layerStructure.length - 1 ? "output" : "hidden");
                neurons[i].push(neuron);
            }
        }

        // Generate connections for each layer
        for (let i = 0; i < neurons.length; i++) {
            // Stop the loop on the output neurons
            if (i == neurons.length - 1) {
                break;
            }

            for (let j = 0; j < neurons[i].length; j++) {
                const fromNeuron = neurons[i][j];

                for (let k = 0; k < neurons[i + 1].length; k++) {
                    const toNeuron = neurons[i + 1][k];
                    const weight = Math.random() * 2 - 1;

                    const conn = new Connection(weight, fromNeuron, toNeuron);

                    fromNeuron.connections.push(conn);
                    toNeuron.backConnections.push(conn);
                }
            }
        }

        return new NeuralNetwork(neurons);
    }
}
