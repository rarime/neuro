namespace MO_32_1_Polezhaeva_Rin.NeuroNet
{
    enum MemoryMode // режим работы памяти
    {
        GET,    // считывание памяти
        SET,    // сохранение памяти
        INIT    // инициализация памяти
    }

    enum NeuronType
    {
        Hidden,
        Output
    }

    enum NetworkMode
    {
        Train,
        Test,
        Demo
    }
}