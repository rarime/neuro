using System;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Windows.Forms;
using MO_32_1_Polezhaeva_Rin.NeuroNet;

namespace MO_32_1_Polezhaeva_Rin
{
    public partial class Form1 : Form
    {
        private double[] inputPixels;
        private Network network;

        public Form1()
        {
            InitializeComponent();
            inputPixels = new double[15];
            network = new Network();
            InitializeNeuralNetwork();
        }

        private void InitializeNeuralNetwork()
        {
            TestNetwork();
            TrainNetwork();
            TestNetwork();
        }

        private void TestNetwork()
        {
            network.Test(network);
            UpdateChartWithErrorRates("test");
        }

        private void TrainNetwork()
        {
            network.Train(network);
            UpdateChartWithErrorRates("train");
        }

        private void UpdateChartWithErrorRates(string a)
        {
            //chart2.Series[0].Points.Clear(); // Clear existing points
            chart2.Series[0].Color = Color.Red;

            chart2.Series[0].BorderWidth = 2;
            chart1.Series[0].BorderWidth = 2;
            for (int i = 0; i < network.E_error_avr.Length; i++)
            {
                chart2.Series[0].Points.AddY(network.E_error_avr[i]);
                chart1.Series[0].Points.AddY(network.AccuracyHistory[i] * 100);

            }

        }

        public void changingStatePixelButtonClink(object sender, EventArgs e)
        {
            Console.WriteLine(((Button)sender).BackColor);
            if (((Button)sender).BackColor == Color.White)
            {
                ((Button)sender).BackColor = Color.Black;
                inputPixels[((Button)sender).TabIndex] = 0d;
            }
            else
            {
                ((Button)sender).BackColor = Color.White;
                inputPixels[((Button)sender).TabIndex] = 1d;
            }
        }

        public void buttonSaveTrainSampleCLick(object sender, EventArgs e)
        {
            string path = AppDomain.CurrentDomain.BaseDirectory + "train_2.txt";
            string tempStr = numericUpDown1.Value.ToString();

            for (int i = 0; i < inputPixels.Length; i++)
            {
                tempStr += " " + inputPixels[i].ToString();
            }
            tempStr += "\n";
            File.AppendAllText(path, tempStr);
        }

        private void recognize_Click(object sender, EventArgs e)
        {
            network.ForwardPass(network, inputPixels);
            label_output.Text = network.Fact.ToList().IndexOf(network.Fact.Max()).ToString();
            Console.Write(network.Fact.Max());
            label_probability.Text = (100 * network.Fact.Max()).ToString("0.00") + " %";
        }

        private void button_train_Click(object sender, EventArgs e)
        {
            TrainNetwork();
        }

        private void button19_Click(object sender, EventArgs e)
        {
            TestNetwork();
        }

    }
}