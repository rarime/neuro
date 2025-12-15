using System;
using static System.Math;

namespace MO_32_1_Polezhaeva_Rin.NeuroNet
{
    internal class Neuron
    {
        private NeuronType type;
        private double[] weights;
        private double[] inputs;
        private double output;
        private double derivative;

        private double a = 0.01d;

        public double[] Weighs { get => weights; set => weights = value; }
        public double[] Inputs { get => inputs; set => inputs = value; }
        public double Output { get => output; }
        public double Derivative { get => derivative; }

        public Neuron(double[] memoryWeights, NeuronType typeNeuron)
        {
            weights = memoryWeights;
            type = typeNeuron;
        }

        public void activator(double[] i)
        {
            inputs = i;

            double sum = weights[0];

            for (int j = 0; j < inputs.Length; j++)
            {
                sum += inputs[j] * weights[j + 1];
            }
            switch (type)
            {
                case NeuronType.Hidden:
                    output = HyperbolicTangent(sum);
                    derivative = HyperbolicTangent_Derivative(sum);
                    break;
                case NeuronType.Output:
                    output = Exp(sum);
                    break;
            }
        }

        // Функция активации
            private double HyperbolicTangent(double sum)
            {
                return Math.Tanh(sum);
            }

            // Производная гиперболического тангенса
            private double HyperbolicTangent_Derivative(double sum)
            {
                double exp2x = Math.Exp(2 * sum);
                return 4 * exp2x / Math.Pow(exp2x + 1, 2);
            }
    }
}