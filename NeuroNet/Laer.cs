using MO_32_1_Polezhaeva_Rin.NeuroNet;
using System;
using System.IO;

namespace MO_32_1_Polezhaeva_Rin.NeuroNet
{
    abstract class Layer
    {
        protected string name_layer;
        string pathDirWeights;
        string pathFileWeights;
        protected int numOfNeurons;
        protected int numOfPrevNeurons;
        protected const double learningRate = 0.045;
        protected const double momentum = 0.01;
        protected const double dropoutRate = 0.3;
        protected bool[] dropoutMask;
        protected bool isTraining = true;
        protected Random rng = new Random();
        protected double[,] lastDeltaWeights;
        protected Neuron[] neurons;

        public Neuron[] Neurons { get => neurons; set => neurons = value; }
        public bool IsTraining { get => isTraining; set => isTraining = value; }

        public double[] Data
        {
            set
            {
                for (int i = 0; i < numOfNeurons; i++)
                {
                    if (isTraining && dropoutMask != null && dropoutMask[i])
                    {
                        // Нейрон отключен дропаутом
                        double[] zeroInputs = new double[value.Length];
                        Neurons[i].activator(zeroInputs);
                    }
                    else
                    {
                        Neurons[i].activator(value);
                    }
                }
            }
        }

        protected Layer(int non, int nopn, NeuronType nt, string nm_Layer)
        {
            numOfNeurons = non;
            numOfPrevNeurons = nopn;
            Neurons = new Neuron[non];
            dropoutMask = new bool[non];
            name_layer = nm_Layer;
            pathDirWeights = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "memory");
            pathFileWeights = Path.Combine(pathDirWeights, name_layer + "_memory.csv");

            lastDeltaWeights = new double[non, nopn + 1];
            double[,] Weighs;

            if (File.Exists(pathFileWeights))
            {
                Weighs = WeightInitialize(MemoryMode.GET, pathFileWeights);
            }
            else
            {
                Directory.CreateDirectory(pathDirWeights);
                Weighs = WeightInitialize(MemoryMode.INIT, null);
            }

            for (int i = 0; i < non; i++)
            {
                double[] tmp_weights = new double[nopn + 1];
                for (int j = 0; j < nopn + 1; j++)
                {
                    tmp_weights[j] = Weighs[i, j];
                }
                Neurons[i] = new Neuron(tmp_weights, nt);
            }

            if (!File.Exists(pathFileWeights))
            {
                SaveWeights();
            }
        }

        public void GenerateDropoutMask()
        {
            if (!isTraining) return;

            for (int i = 0; i < numOfNeurons; i++)
            {
                dropoutMask[i] = rng.NextDouble() < dropoutRate;
            }
        }

        public double[] ApplyDropoutScaling(double[] outputs)
        {
            if (!isTraining && dropoutRate > 0)
            {
                double scale = 1.0 / (1.0 - dropoutRate);
                for (int i = 0; i < outputs.Length; i++)
                {
                    outputs[i] *= scale;
                }
            }
            return outputs;
        }

        public void SaveWeights()
        {
            double[,] weights = new double[numOfNeurons, numOfPrevNeurons + 1];

            for (int i = 0; i < numOfNeurons; i++)
            {
                for (int j = 0; j < numOfPrevNeurons + 1; j++)
                {
                    weights[i, j] = Neurons[i].Weighs[j];
                }
            }

            SaveWeightsToFile(weights, pathFileWeights);
        }

        private void SaveWeightsToFile(double[,] weights, string path)
        {
            string[] outLines = new string[numOfNeurons];
            for (int i = 0; i < numOfNeurons; i++)
            {
                string[] parts = new string[numOfPrevNeurons + 1];
                for (int j = 0; j < numOfPrevNeurons + 1; j++)
                {
                    parts[j] = weights[i, j].ToString(System.Globalization.CultureInfo.InvariantCulture);
                }
                outLines[i] = string.Join(";", parts);
            }

            Directory.CreateDirectory(Path.GetDirectoryName(path));
            File.WriteAllLines(path, outLines);
        }

        public double[,] WeightInitialize(MemoryMode mm, string path)
        {
            Random random = new Random();
            char[] delim = new char[] { ';', ' ' };
            string[] tmpStrWeights;
            double[,] weights = new double[numOfNeurons, numOfPrevNeurons + 1];

            switch (mm)
            {
                case MemoryMode.GET:
                    tmpStrWeights = File.ReadAllLines(path);
                    string[] memory_element;
                    for (int i = 0; i < numOfNeurons; i++)
                    {
                        memory_element = tmpStrWeights[i].Split(delim);
                        for (int j = 0; j < numOfPrevNeurons + 1; j++)
                        {
                            weights[i, j] = double.Parse(memory_element[j].Replace(',', '.'),
                                System.Globalization.CultureInfo.InvariantCulture);
                        }
                    }
                    break;

                case MemoryMode.SET:
                    for (int i = 0; i < numOfNeurons; i++)
                    {
                        for (int j = 0; j < numOfPrevNeurons + 1; j++)
                        {
                            weights[i, j] = Neurons[i].Weighs[j];
                        }
                    }

                    string[] outLines = new string[numOfNeurons];
                    for (int i = 0; i < numOfNeurons; i++)
                    {
                        string[] parts = new string[numOfPrevNeurons + 1];
                        for (int j = 0; j < numOfPrevNeurons + 1; j++)
                        {
                            parts[j] = weights[i, j].ToString(
                                System.Globalization.CultureInfo.InvariantCulture);
                        }
                        outLines[i] = string.Join(";", parts);
                    }

                    Directory.CreateDirectory(Path.GetDirectoryName(path));
                    File.WriteAllLines(path, outLines);
                    break;

                case MemoryMode.INIT:
                    double scale = Math.Sqrt(2.0 / numOfPrevNeurons);

                    for (int i = 0; i < numOfNeurons; i++)
                    {
                        for (int j = 0; j < numOfPrevNeurons + 1; j++)
                        {
                            weights[i, j] = (random.NextDouble() * 2 - 1) * scale;
                        }
                    }
                    weights = avg(weights, numOfNeurons, numOfPrevNeurons + 1);
                    weights = sign2(weights, numOfNeurons, numOfPrevNeurons + 1);
                    break;
            }
            return weights;
        }

        abstract public void Recognize(Network net, Layer nextLayer);
        abstract public double[] BackwardPass(double[] stuff);

        private double[,] sign2(double[,] weights, int rows, int cols)
        {
            for (int i = 0; i < rows; ++i)
            {
                double sum = 0;
                for (int j = 0; j < cols; ++j)
                {
                    sum += weights[i, j];
                }
                double mean = sum / cols;

                double variance = 0;
                for (int j = 0; j < cols; ++j)
                {
                    variance += (weights[i, j] - mean) * (weights[i, j] - mean);
                }
                double std = Math.Sqrt(variance / (cols - 1));

                if (std < 1e-12) std = 1e-12;

                for (int j = 0; j < cols; ++j)
                {
                    weights[i, j] = (weights[i, j] - mean) / std;
                }
            }
            return weights;
        }

        private double[,] avg(double[,] weights, int rows, int cols)
        {
            for (int i = 0; i < rows; ++i)
            {
                double sum = 0;
                for (int j = 0; j < cols; ++j)
                {
                    sum += weights[i, j];
                }

                double avg_num = sum / cols;
                for (int j = 0; j < cols; ++j)
                {
                    weights[i, j] -= avg_num;
                }
            }
            return weights;
        }
    }
}