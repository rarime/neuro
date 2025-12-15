using MO_32_1_Polezhaeva_Rin.NeuroNet;

namespace MO_32_1_Polezhaeva_Rin.NeuroNet
{
    class HiddenLayer : Layer
    {
        public HiddenLayer(int non, int nopn, NeuronType nt, string type) :
            base(non, nopn, nt, type)
        { }

        public override void Recognize(Network net, Layer nextLayer)
        {
            double[] hidden_out = new double[numOfNeurons];
            for (int i = 0; i < numOfNeurons; i++)
                hidden_out[i] = neurons[i].Output;

            nextLayer.Data = hidden_out;
        }

        public override double[] BackwardPass(double[] gr_sums)
        {
            double[] gr_sum = new double[numOfPrevNeurons];

            for (int j = 0; j < numOfPrevNeurons; j++)
            {
                double sum = 0;
                for (int k = 0; k < numOfNeurons; k++)
                    sum += neurons[k].Weighs[j + 1] * neurons[k].Derivative *
                        gr_sums[k];

                gr_sum[j] = sum;
            }

            // цикл коррекции синаптических весов
            for (int i = 0; i < numOfNeurons; i++)
                for (int n = 0; n < numOfPrevNeurons + 1; n++)
                {
                    double deltaw;
                    if (n == 0) // если порог
                        deltaw = momentum * lastDeltaWeights[i, 0] +
                            learningRate * neurons[i].Derivative * gr_sums[i];
                    else
                        deltaw = momentum * lastDeltaWeights[i, n] +
                            learningRate * neurons[i].Inputs[n - 1] *
                            neurons[i].Derivative * gr_sums[i];

                    lastDeltaWeights[i, n] = deltaw;
                    neurons[i].Weighs[n] += deltaw; // коррекция весов
                }
            return gr_sum;
        }
    }
}