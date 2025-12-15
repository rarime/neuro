using MO_32_1_Polezhaeva_Rin.NeuroNet;
using System.Linq;
using System;

namespace MO_32_1_Polezhaeva_Rin.NeuroNet
{
    class Network
    {
        private InputLaer input_layer = null;
        private HiddenLayer hidden_layer1 = new HiddenLayer(71, 15, NeuronType.Hidden, nameof(hidden_layer1));
        private HiddenLayer hidden_layer2 = new HiddenLayer(33, 71, NeuronType.Hidden, nameof(hidden_layer2));
        private OutputLayer output_layer = new OutputLayer(10, 33, NeuronType.Output, nameof(output_layer));
        private double[] fact = new double[20];
        private double[] e_error_avr;//среднее значение энергии эпохи обучения
        private double[] accuracy_history; // история точности

        public double[] Fact { get => fact; }

        public double[] E_error_avr { get => e_error_avr; set => e_error_avr = value; }
        public double[] AccuracyHistory { get => accuracy_history; }
        public Network() { }

        public void ForwardPass(Network net, double[] netInput)
        {
            net.hidden_layer1.Data = netInput;
            net.hidden_layer1.Recognize(null, net.hidden_layer2);
            net.hidden_layer2.Recognize(null, net.output_layer);
            net.output_layer.Recognize(net, null);
        }

        public void Train(Network net)
        {
            net.input_layer = new InputLaer(NetworkMode.Train);
            int epoches = 10;
            double tmpSumError;
            double[] errors;
            double[] temp_gsums1;
            double[] temp_gsums2;

            e_error_avr = new double[epoches];
            double[] accuracy = new double[epoches]; // для хранения точности

            for (int k = 0; k < epoches; k++)
            {
                e_error_avr[k] = 0;
                net.input_layer.Shuffling_Array_Rows(net.input_layer.Trainset);
                int correctPredictions = 0;
                int totalSamples = net.input_layer.Trainset.GetLength(0);

                for (int i = 0; i < net.input_layer.Trainset.GetLength(0); i++)
                {

                    double[] tmpTrain = new double[15];
                    for (int j = 0; j < tmpTrain.Length; j++)
                    {
                        tmpTrain[j] = net.input_layer.Trainset[i, j + 1];
                    }

                    ForwardPass(net, tmpTrain);
                    // Подсчёт точности
                    int predicted = Array.IndexOf(net.Fact, net.Fact.Max());
                    int actual = (int)net.input_layer.Trainset[i, 0];
                    if (predicted == actual)
                        correctPredictions++;

                    tmpSumError = 0;
                    errors = new double[net.fact.Length];
                    for (int x = 0; x < errors.Length; x++)
                    {
                        if (x == net.input_layer.Trainset[i, 0])
                            errors[x] = 1.0 - net.fact[x];
                        else
                            errors[x] = -net.fact[x];

                        tmpSumError += errors[x] * errors[x] / 2;
                    }

                    e_error_avr[k] += tmpSumError / errors.Length;


                    temp_gsums2 = net.output_layer.BackwardPass(errors);
                    temp_gsums1 = net.hidden_layer2.BackwardPass(temp_gsums2);
                    net.hidden_layer1.BackwardPass(temp_gsums1);
                }
                e_error_avr[k] /= net.input_layer.Trainset.GetLength(0);
                accuracy[k] = (double)correctPredictions / totalSamples;
            }

            net.input_layer = null;


            net.hidden_layer1.WeightInitialize(MemoryMode.SET, "memory/" + nameof(hidden_layer1) + "_memory.csv");
            net.hidden_layer2.WeightInitialize(MemoryMode.SET, "memory/" + nameof(hidden_layer2) + "_memory.csv");
            net.output_layer.WeightInitialize(MemoryMode.SET, "memory/" + nameof(output_layer) + "_memory.csv");
            net.accuracy_history = accuracy;

        }

        public void Test(Network net)
        {
            net.input_layer = new InputLaer(NetworkMode.Test);
            int epoches = 10;
            double tmpSumError;
            double[] errors;
            double[] temp_gsums1;
            double[] temp_gsums2;
            double[] accuracy = new double[epoches];


            e_error_avr = new double[epoches];
            for (int k = 0; k < epoches; k++)
            {
                e_error_avr[k] = 0;
                net.input_layer.Shuffling_Array_Rows(net.input_layer.Testset);
                int correctPredictions = 0;
                int totalSamples = net.input_layer.Testset.GetLength(0);

                for (int i = 0; i < net.input_layer.Testset.GetLength(0); i++)
                {
                    double[] tmpTrain = new double[15];
                    for (int j = 0; j < tmpTrain.Length; j++)
                    {
                        tmpTrain[j] = net.input_layer.Testset[i, j + 1];
                    }

                    ForwardPass(net, tmpTrain);
                    int predicted = Array.IndexOf(net.Fact, net.Fact.Max());
                    int actual = (int)net.input_layer.Testset[i, 0];
                    if (predicted == actual)
                        correctPredictions++;
                    tmpSumError = 0;
                    errors = new double[net.fact.Length];
                    for (int x = 0; x < errors.Length; x++)
                    {
                        if (x == net.input_layer.Testset[i, 0])
                            errors[x] = 1.0 - net.fact[x];
                        else
                            errors[x] = -net.fact[x];

                        tmpSumError += errors[x] * errors[x] / 2;
                    }

                    e_error_avr[k] += tmpSumError / errors.Length;
                }
                e_error_avr[k] /= net.input_layer.Testset.GetLength(0);
                accuracy[k] = (double)correctPredictions / totalSamples;

            }

            net.input_layer = null;
            net.accuracy_history = accuracy;



            net.hidden_layer1.WeightInitialize(MemoryMode.SET, "memory/" +nameof(hidden_layer1) + "_memory.csv");
            net.hidden_layer2.WeightInitialize(MemoryMode.SET, "memory/"+nameof(hidden_layer2) + "_memory.csv");
            net.output_layer.WeightInitialize(MemoryMode.SET, "memory/" + nameof(output_layer) + "_memory.csv");
        }
    }
}