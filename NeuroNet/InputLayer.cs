using MO_32_1_Polezhaeva_Rin.NeuroNet;
using System;
using System.IO;

namespace MO_32_1_Polezhaeva_Rin.NeuroNet
{
    class InputLaer
    {
        private double[,] trainset;
        private double[,] testset;

        public double[,] Trainset { get => trainset; }

        public double[,] Testset { get => testset; }

        public InputLaer(NetworkMode nm)
        {
            string path = AppDomain.CurrentDomain.BaseDirectory;
            string[] tmpArrStr;
            string[] tmpStr;

            switch (nm)
            {
                case NetworkMode.Train:
                    tmpArrStr = File.ReadAllLines(path + "train.txt");
                    trainset = new double[tmpArrStr.Length, 16];

                    for (int i = 0; i < tmpArrStr.Length; i++)
                    {
                        tmpStr = tmpArrStr[i].Split(' ');

                        for (int j = 0; j < 16; j++)
                        {
                            trainset[i, j] = double.Parse(tmpStr[j]);
                        }
                    }
                    Shuffling_Array_Rows(trainset);
                    break;
                case NetworkMode.Test:
                    tmpArrStr = File.ReadAllLines(path + "test.txt");
                    testset = new double[tmpArrStr.Length, 16];

                    for (int i = 0; i < tmpArrStr.Length; i++)
                    {
                        tmpStr = tmpArrStr[i].Split(' ');

                        for (int j = 0; j < 16; j++)
                        {
                            testset[i, j] = double.Parse(tmpStr[j]);
                        }
                    }
                    Shuffling_Array_Rows(testset);
                    break;
            }
        }

        public void Shuffling_Array_Rows(double[,] arr)
        {
            {
                // Алгоритм Фишера–Йетса: перетасовка строк двумерного массива
                int rows = arr.GetLength(0);
                int columns = arr.GetLength(1);

                Random rnd = new Random(); // ⚠️ Лучше передавать Random извне или использовать статический экземпляр

                // Идем с конца массива к началу
                for (int i = rows - 1; i > 0; i--)
                {
                    // Выбираем случайный индекс из [0, i] (включительно)
                    int randomIndex = rnd.Next(0, i + 1); // ← ИСПРАВЛЕНО: было rnd.Next(1, i + 1)

                    // Обмен строк i и randomIndex
                    if (i != randomIndex) // можно и без условия, но так чуть эффективнее
                    {
                        for (int j = 0; j < columns; j++)
                        {
                            double temp = arr[i, j];
                            arr[i, j] = arr[randomIndex, j];
                            arr[randomIndex, j] = temp;
                        }
                    }
                }
            }

        }
    }
}