using MO_32_1_Polezhaeva_Rin.NeuroNet;

namespace MO_32_1_Polezhaeva_Rin.NeuroNet
{
    class OutputLayer : Layer
    {
        public OutputLayer(int non, int nopn, NeuronType nt, string type) :
            base(non, nopn, nt, type)
        { }

        public override void Recognize(Network net, Layer nextLayer)
        {
            double[] outputs = new double[neurons.Length];
            double e_sum = 0;

            for (int i = 0; i < neurons.Length; i++)
            {
                outputs[i] = neurons[i].Output;
                e_sum += outputs[i];
            }

            // Применяем масштабирование дропаута
            outputs = ApplyDropoutScaling(outputs);

            for (int i = 0; i < neurons.Length; i++)
                net.Fact[i] = outputs[i] / e_sum;
        }

        public override double[] BackwardPass(double[] errors)
        {
            double[] gr_sum = new double[numOfPrevNeurons + 1];

            for (int j = 0; j < numOfPrevNeurons; j++)
            {
                double sum = 0;
                for (int k = 0; k < numOfNeurons; k++)
                {
                    if (!(isTraining && dropoutMask != null && dropoutMask[k]))
                    {
                        sum += neurons[k].Weighs[j + 1] * errors[k];
                    }
                }
                gr_sum[j] = sum;
            }

            for (int i = 0; i < numOfNeurons; i++)
            {
                // Пропускаем нейроны отключенные дропаутом
                if (isTraining && dropoutMask != null && dropoutMask[i])
                    continue;

                for (int n = 0; n < numOfPrevNeurons + 1; n++)
                {
                    double deltaw;
                    if (n == 0)
                        deltaw = momentum * lastDeltaWeights[i, 0] + learningRate * errors[i];
                    else
                        deltaw = momentum * lastDeltaWeights[i, n] +
                            learningRate * neurons[i].Inputs[n - 1] * errors[i];

                    lastDeltaWeights[i, n] = deltaw;
                    neurons[i].Weighs[n] += deltaw;
                }
            }
            return gr_sum;
        }
    }
}