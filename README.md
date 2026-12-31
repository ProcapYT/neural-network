# Redes neuronales desde cero

En este proyecto se construyen redes neuronales desde cero sin el uso de ninguna librería externa, el proyecto está hecho con typescript, es decir, javascript con tipos.

## Funcionamiento

Una red neuronal tiene tres tipos de neuronas, las de entrada (input) que son las primeras y a las que se le da la información, las de salida (output) que son las últimas y en las que sale el resultado y las del medio que son opcionales y se llaman capas ocultas (hidden layers).

Cada neurona está conectada a todas las neuronas de la siguiente capa, cada neurona tiene un número, en este proyecto se llama `value`, es el número que se encuentra en la neurona en ese momento y otro que se llama `bias`, las de input siempre lo van a tener en 0.

Cada conexión tiene un valor que se llama `weight` o peso, este determina la "importancia" de esa conexión, si esta neurona no tiene mucha relación con otra, el peso de la conexión entre las dos será muy bajo.

Los valores empiezan en las neuronas de input y se multiplican por los pesos de las conexiones para llegar a la siguiente capa, una vez todas las neuronas de la siguiente capa hayan recivido sus valores (lo normal es que cada neurona reciva varios valores, uno por cada neurona de la anterior capa) se suman y se le añade el `bias` de la neurona en la que están y por último se aplica una función de activación, con esos nuevos valores se pasa a la siguiente capa hasta que se llegue a la última, las neuronas de output tendrán los resultados.

La fórmula para una neurona sería:

$$
z = f(\sum_{i=1}^{n} w_i x_i + b)
$$

- f -> Función de activación
- w -> Peso de la anterior conexión
- x -> El valor de la anterior neurona
- b -> Bias de la neurona

### Funciones de activación

Estas son todas las funciones de activación programadas:
- ReLU (Rectified Linear Unit)

$$
f(x) = \begin{cases}
x & \text{si } x > 0 \\
0 & \text{si } x \leq 0
\end{cases}
$$

- Leaky ReLU

$$
f(x) = \begin{cases}
x & \text{si } x > 0 \\
\alpha x & \text{si } x \leq 0
\end{cases}
$$

- ELU (Exponential Linear Unit)

$$
f(x) = \begin{cases}
x & \text{si } x > 0 \\
\alpha(e^x-1) & \text{si } x \leq 0
\end{cases}
$$

- tanh (Tangete Hiperbólica)

$$
f(x) = \tanh(x)
$$

- Sigmoid ($\sigma$)

$$
\sigma(x) = \frac{1}{1+e^{-x}}
$$

- Softplus

$$
f(x) = \ln(1 + e^x)
$$

- SiLU (Sigmoid Linear Unit o Swish)

$$
f(x) = \frac{x}{1 + e^{-x}}
$$

$$
f(x) = x \cdot \sigma(x)
$$

- Softsign

$$
f(x) = \frac{x}{1 + |x|}
$$

- Lineal (none)

$$
f(x) = x
$$

## Entrenamiento

Para entrenar la red neuronal se usa un algoritmo que se llama `backPropagation`.

1. Predice las salidas con la red neuronal que hay ahora mismo usando la función `predict`.
2. Calcula la pérdida (`loss`) con esta fórmula:

$$
L = \frac{1}{2}\sum_{i=1}^{n}(t_i - y_i)^2
$$

3. Se calculan los `delta` de las neuronas de output:

$$
\delta = (y - t) \cdot f'(z)
$$

4. Se calculan los bias de las neuronas de output:

$$
b_{new} = b_{old} - \eta \cdot \delta
$$

4. Se calculan los gradientes de todas las conexiones conectadas a las neuronas de output multiplicando el delta por el valor de la neurona de la que viene la conexión, es decir, la capa anterior:

$$
gradient = \delta \cdot z_{from}
$$

5. Se calculan los deltas de todas las neuronas hidden con una fórmula un poco distinta a la de las de output, se calcula el error como la suma de todas las multiplicaciones del peso por el valor de la siguiente neurona de cada conexión:

$$
E = \sum_{i=1}^{n}w_i \cdot \delta_{to_i}
$$

$$
\delta = E \cdot f'(z)
$$

6. Se calcula el bias de las neuronas hidden y los gradientes de las conextiones con las mismas fórmulas que las de output.
7. Se actualizan los pesos de todas las conexiones:

$$
w_{new} = w_{old} - \eta \cdot gradient
$$

## Requerimientos

- [node.js](https://nodejs.org/en) 20.x.x o mayor
- npm (normalmente instalado automáticamente con nodejs)

## Instalación

Cuando se haya clonado el repositorio se deberán instalar las librerías para poder usar typescript con:

```bash
npm i
```
o
```bash
npm install
```

## Uso

### Testing
```bash
npm test
```
Ejecuta `test/test.ts` este archivo no existe por defecto, este comando es solo para probar lo que quieras

```bash
npm run test:network
```
Compila el archivo `test/network.test.ts` de typescript a javascript y lo ejecuta, este archivo construye manualmente una red neuronal y la usa, simplemente para testear que los valores que da la red son correctos

```bash
npm run test:training
```
Compila `test/train.test.ts` y lo ejecuta, en este caso se construye la red neuronal con la función `build` que se explica más adelante y se entrena con los datos de la puerta lógica `xor`, con 100,000 pasadas la pérdida suele ser de alrededor de 0.00004. Además guarda el modelo entrenado en `models/xor.json` para que se pueda cargar y reutilizar luego

```bash
npm run test:vision
```
Ejecuta el archivo en `test/vision.test.ts` que entrena un modelo bastante grande con los datos que hay en `train_data/vision/`, son imágenes en blanco y negro de números del 0 al 9

### Ejecución

```bash
npm run upscale "--" --input input_path --vision vision_path --upscale upscale_path
```
Este comando utiliza un autoencoder muy simple, primero transforma la imagen de entrada (28x28) que tiene que ser la imagen de un número, en el número en sí, por ejemplo un 7 debería dar este resultado si el modelo fuera perfecto:
```
[0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
 0  1  2  3  4  5  6  7  8  9
```
Luego otro modelo utiliza ese resultado para crear una imagen de 64x64 de ese mismo dígito en la carpeta `output/`, hay imágenes de prueba en `input/`

Los argumentos `--vision` y `--upscale` no son necesarios, si no se especifican el programa utilizará `model/vision.json` y `model/upscale.json` respectivamente. Si alguno de los modelos no existe, el programa automaticamente entrenará uno nuevo y lo pondrá en el directorio especificado.

## Código

El código principal está en `src/`

### `src/network.ts`

Es la base del proyecto, este código tiene 3 clases `Neuron`, `Connection` y `NeuralNetwork`.

### Neuron

Esta clase representa una sola neurona, cada neurona tiene estos valores:
```js
connections: Array<Connection>;
backConnections: Array<Connection>;
bias: number;
activationFunction: ActivationFunction;
neuronType: NeuronType;
value: number = 0;
input: number = 0;
delta: number = 0;
```
- `connections` son las conexiones con las neuronas de la siguiente capa.
- `backConnections` son las conexiones con las neuronas de la capa anterior.
- `neuronType` dice a que tipo de capa pertenece esta neurona (`hidden`, `input` o `output`).
- `value` dice que valor hay ahora mismo en esta neurona.
- `input` es muy parecido al value, es el valor pero antes de activar la neurona.
- `delta` dice cuánto afecta el valor de esta neurona al output.

La clase también tiene varias funciones: 
- `activate` añade el bias y aplica la función de activación.
- `getActivationDerivative` ejecuta la derivada de la función de activación de la neurona con el valor que se le pase (esto solo se usa en el backpropagation).
- `propagate` coge el valor de esta neurona y se lo pasa a todas las siguientes neuronas ya multiplicado por el peso de la conexión (usa `connections`).
- `calculate` calcula el valor de esta neurona con todas las anteriores (usa `backConnections`).
- `free` libera el valor que hay ahora mismo en la neurona para que se pueda volver a usar más tarde.

### Connection

Esta clase es muy simple, solamente representa la conexión entre dos neuronas, de la que viene `fromNeuron`, a la que va `toNeuron`, el peso `weight` y la importancia que tiene con el output `gradient`.

### NeuralNetwork

Esta clase es una combinación de las dos anteriores, es la estructura de todas las neuronas conectadas entre sí, solo tiene un valor `layers`, es una lista de dos dimensiones con las neuronas, se vería así en una red con 3 neuronas de input, 5 hidden y 2 de output:

```
[[x1, x2, x3],
[h1, h2, h3, h4, h5],
[y1, y2]]
```

La variable `parameters` te dice como de grande es la red, por ejemplo, ChatGPT-3 tiene aproximadamente 175 billones. Los modelos de este proyecto son mucho más pequeños, el identificador de números tiene aproximadamente 109 mil

Las funciones de esta clase son:
- `predict` coge los valores de entrada se se ponen en las neuronas de input, ejecuta toda la red con ellos y devuelve los valores que están en el output.
- `build` crea una nueva red neuronal (sin entrenar) se especifica el número de neuronas de entrada y para las siguientes capas se especifica el número de neuronas y la función de activación, como las neuronas de input no se activan nunca, no es necesario especificar una función de activación.
- `backPropagation` es la función básica que se usa para entrenar la red, se ha explicado ya como funciona.
- `train` ejecuta la función `backPropagation` muchas veces con todo lo que se le pase para entrenar y devuelve la pérdida después de entrenar.
- `getExportData` devuelve los datos que guarda `save`
- `loadExportData` carga un modelo como `load` pero en vez de abrir un archivo lo hace con los datos que devuelve `getExportData`
- `save` guarda el modelo en una carpeta para poder cargarlo luego otra vez cuando sea
- `load` carga un modelo guardado

### `src/upscale.ts`

Es el archivo que se ejecuta con el comando especificado en el apartado de [Ejecución](#ejecución). Este programa automaticamente entrena dos modelos si no existen, uno se llama `vision` que tarda 25 minutos en entrenarse y pesa 20MB y el otro se llama `upscale` que tarde 5 minutos en entrenarse y pesa 400MB, este segundo modelo es mucho más grande pero tarda menos en entrenarse porque se le pasan muchos menos datos de entrenamiento, a vision se le pasan unos 20MB de datos 50 veces y a upscale se le pasan 150KB 200 veces

### `src/utils.ts`

Este archivo solo contiene funciones útiles para otros archivos, estas funciones son:
- `getArgv` que devuelve lo que haya después de una clave en un comando, por ejemplo si el comando es `npm test "--" --input input/test.png` y pides "--input" devolverá "input/test.png"
- `exists` simplemente mira si un archivo o una carpeta existe, intenta accederlo y si da error es porque no está ahí
- `formatNumber` formatea números grandes para que sean más comodos y fáciles de leer, por ejemplo 2219567 pasaría a ser 2.2M
- `rotateScaleImage` esta se usa mayormente para entrenar el modelo de vision, esta función rota y escala un poco una imagen para el modelo se acostumbre a números un poco distintos y sea más preciso
