#include "matrix.h"
#include "utils.h"

bool compare(float *arr1, float *arr2, size_t size) {
    for(int i = 0; i < size; i++) {
        if(arr1[i] != arr2[i]) {
            return false;
        }
    }
    return true;
}

int main(int argc, char **argv) {
    auto fSeed = std::chrono::system_clock::now().time_since_epoch().count();

    {
        std::cout << "zero mat test" << std::endl;
        auto m = 3;
        auto n = 3;

        float arrX[] = {0.0f, 0.0f, 0.0f, 
                        0.0f, 0.0f, 0.0f, 
                        0.0f, 0.0f, 0.0f};

        float arrY[] = {0.0f, 0.0f, 0.0f, 
                        0.0f, 0.0f, 0.0f, 
                        0.0f, 0.0f, 0.0f};

        auto arrZ1 = Utils::create_array<float>(m*n);
        auto arrZ2 = Utils::create_array<float>(m*n);
        
        auto matY = Matrix(arrY, m, n);
        auto matX = Matrix(arrX, m, n);
        auto matZ1 = Matrix(arrZ1, m, n);
        auto matZ2 = Matrix(arrZ1, m, n);

        matY.gemm(matX, matZ1);

        auto zmatY = ZeroMatrix(matY);
        auto zmatX = ZeroMatrix(matX);

        zmatY.gemm(matX, matZ2);
        std::cout << "zero * mat equal: " << compare(arrZ1, arrZ2, m*n) << std::endl;

        zmatY.gemm(zmatX, matZ2);
        std::cout << "zero * zero equal: " << compare(arrZ1, arrZ2, m*n) << std::endl;

        matY.gemm(zmatX, matZ2);
        std::cout << "mat * zero equal: " << compare(arrZ1, arrZ2, m*n) << std::endl;
    }
    
    {
        std::cout << "diag mat test" << std::endl;
        auto m = 3;
        auto n = 3;

        float arrXd[] = {1.0f, 0.0f, 0.0f, 
                         0.0f, 2.0f, 0.0f, 
                         0.0f, 0.0f, 3.0f};
                         
        auto arrXc = Utils::create_array<float>(m*n);

        float arrYd[] = {3.0f, 0.0f, 0.0f, 
                         0.0f, 2.0f, 0.0f, 
                         0.0f, 0.0f, 1.0f};
                         
        auto arrYc = Utils::create_array<float>(m*n);
        Utils::randomize_array<float>(arrXc, m*n, -1.0, 1.0, fSeed);
        Utils::randomize_array<float>(arrYc, m*n, -1.0, 1.0, fSeed);

        auto arrZdd1 = Utils::create_array<float>(m*n);
        auto arrZdc1 = Utils::create_array<float>(m*n);
        auto arrZcd1 = Utils::create_array<float>(m*n);
        auto arrZcc1 = Utils::create_array<float>(m*n);

        auto arrZdd2 = Utils::create_array<float>(m*n);
        auto arrZdc2 = Utils::create_array<float>(m*n);
        auto arrZcd2 = Utils::create_array<float>(m*n);
        auto arrZcc2 = Utils::create_array<float>(m*n);
        
        auto matYd = Matrix(arrYd, m, n);
        auto matYc = Matrix(arrYc, m, n);
        auto matXd = Matrix(arrXd, m, n);
        auto matXc = Matrix(arrXc, m, n);
        
        auto matZdd1 = Matrix(arrZdd1, m, n);
        auto matZcd1 = Matrix(arrZcd1, m, n);
        auto matZdc1 = Matrix(arrZdc1, m, n);
        auto matZcc1 = Matrix(arrZcc1, m, n);
        
        auto matZdd2 = Matrix(arrZdd2, m, n);
        auto matZcd2 = Matrix(arrZcd2, m, n);
        auto matZdc2 = Matrix(arrZdc2, m, n);
        auto matZcc2 = Matrix(arrZcc2, m, n);

        matYd.gemm(matXd, matZdd1);
        matYc.gemm(matXd, matZcd1);
        matYd.gemm(matXc, matZdc1);
        matYc.gemm(matXc, matZcc1);

        auto dmatYd = DiagMatrix(matYd);
        auto dmatXd = DiagMatrix(matXd);

        dmatYd.gemm(matXd, matZdd2);
        std::cout << "diag * diag equal: " << compare(arrZdd1, arrZdd2, m*n) << std::endl;

        dmatYd.gemm(matXc, matZdc2);
        std::cout << "diag * mat equal: " << compare(arrZdc1, arrZdc2, m*n) << std::endl;

        matYc.gemm(matXd, matZcd2);
        std::cout << "mat * diag equal: " << compare(arrZcd1, arrZcd2, m*n) << std::endl;

        matYc.gemm(matXc, matZcc2);
        std::cout << "mat * mat equal: " << compare(arrZcc1, arrZcc2, m*n) << std::endl;

    }
    
    {
        std::cout << "diag3 mat test" << std::endl;
        auto m = 4;
        auto n = 4;

        float arrXd3[] = {1.0f, 2.0f, 0.0f, 0.0f, 
                         2.0f, 3.0f, 4.0f, 0.0f,
                         0.0f, 4.0f, 5.0f, 6.0f,
                         0.0f, 0.0f, 6.0f, 7.0f};

        float arrXd[] = {1.0f, 0.0f, 0.0f, 0.0f, 
                         0.0f, 2.0f, 0.0f, 0.0f,
                         0.0f, 0.0f, 3.0f, 0.0f,
                         0.0f, 0.0f, 0.0f, 4.0f};
                         
        auto arrXc = Utils::create_array<float>(m*n);
        Utils::randomize_array<float>(arrXc, m*n, -1.0, 1.0, fSeed);

        float arrYd3[] = {7.0f, 6.0f, 0.0f, 0.0f, 
                         6.0f, 5.0f, 4.0f, 0.0f,
                         0.0f, 4.0f, 3.0f, 2.0f,
                         0.0f, 0.0f, 2.0f, 1.0f};
                         
        float arrYd[] = {4.0f, 0.0f, 0.0f, 0.0f, 
                         0.0f, 3.0f, 0.0f, 0.0f,
                         0.0f, 0.0f, 2.0f, 0.0f,
                         0.0f, 0.0f, 0.0f, 1.0f};
                         
        auto arrYc = Utils::create_array<float>(m*n);
        Utils::randomize_array<float>(arrYc, m*n, -1.0, 1.0, fSeed);

        auto arrZdd31 = Utils::create_array<float>(m*n);
        auto arrZd3d1 = Utils::create_array<float>(m*n);
        auto arrZd3d31 = Utils::create_array<float>(m*n);
        auto arrZcd31 = Utils::create_array<float>(m*n);
        auto arrZd3c1 = Utils::create_array<float>(m*n);

        auto arrZdd32 = Utils::create_array<float>(m*n);
        auto arrZd3d2 = Utils::create_array<float>(m*n);
        auto arrZd3d32 = Utils::create_array<float>(m*n);
        auto arrZcd32 = Utils::create_array<float>(m*n);
        auto arrZd3c2 = Utils::create_array<float>(m*n);
        
        auto matYd = Matrix(arrYd, m, n);
        auto matYd3 = Matrix(arrYd3, m, n);
        auto matYc = Matrix(arrYc, m, n);
        auto matXd = Matrix(arrXd, m, n);
        auto matXd3 = Matrix(arrXd3, m, n);
        auto matXc = Matrix(arrXc, m, n);
        
        auto matZdd31 = Matrix(arrZdd31, m, n);
        auto matZd3d1 = Matrix(arrZd3d1, m, n);
        auto matZd3d31 = Matrix(arrZd3d31, m, n);
        auto matZcd31 = Matrix(arrZcd31, m, n);
        auto matZd3c1 = Matrix(arrZd3c1, m, n);
        
        auto matZdd32 = Matrix(arrZdd32, m, n);
        auto matZd3d2 = Matrix(arrZd3d2, m, n);
        auto matZd3d32 = Matrix(arrZd3d32, m, n);
        auto matZcd32 = Matrix(arrZcd32, m, n);
        auto matZd3c2 = Matrix(arrZd3c2, m, n);
        

        matYd.gemm(matXd3, matZdd31);
        matYd3.gemm(matXd, matZd3d1);
        matYd3.gemm(matXd3, matZd3d31);
        matYc.gemm(matXd3, matZcd31);
        matYd3.gemm(matXc, matZd3c1);

        auto dmatYd = DiagMatrix(matYd);
        auto d3matYd3 = Diag3Matrix(matYd3);
        auto dmatXd = DiagMatrix(matXd);
        auto d3matXd3 = Diag3Matrix(matXd3);

        dmatYd.gemm(d3matXd3, matZdd32);
        std::cout << "diag * diag3 equal: " << compare(arrZdd31, arrZdd32, m*n) << std::endl;
        d3matYd3.gemm(dmatXd, matZd3d2);
        std::cout << "diag3 * diag equal: " << compare(arrZd3d1, arrZd3d2, m*n) << std::endl;
        d3matYd3.gemm(d3matXd3, matZd3d32);
        std::cout << "diag3 * diag3 equal: " << compare(arrZd3d31, arrZd3d32, m*n) << std::endl;
        matYc.gemm(d3matXd3, matZcd32);
        std::cout << "mat * diag3 equal: " << compare(arrZcd31, arrZcd32, m*n) << std::endl;
        d3matYd3.gemm(matXc, matZd3c2);
        std::cout << "diag3 * mat equal: " << compare(arrZd3c1, arrZd3c2, m*n) << std::endl;
    }

    {
        std::cout << "different dim test" << std::endl;
        auto m = 5;
        auto n = 3;
        auto k = 5;

        float arrXd3[] = {1.0f, 2.0f, 0.0f, 0.0f, 
                         2.0f, 3.0f, 4.0f, 0.0f,
                         0.0f, 4.0f, 5.0f, 6.0f,
                         0.0f, 0.0f, 6.0f, 7.0f};

        float arrXd[] = {1.0f, 0.0f, 0.0f, 0.0f, 
                         0.0f, 2.0f, 0.0f, 0.0f,
                         0.0f, 0.0f, 3.0f, 0.0f,
                         0.0f, 0.0f, 0.0f, 4.0f};
                         
        auto arrYc = Utils::create_array<float>(m*n);
        Utils::randomize_array<float>(arrYc, m*n, -1.0, 1.0, fSeed);

        auto arrZd3c1 = Utils::create_array<float>(m*n);
        auto arrZdc1 = Utils::create_array<float>(m*n);

        auto arrZd3c2 = Utils::create_array<float>(m*n);
        auto arrZdc2 = Utils::create_array<float>(m*n);
        
        auto matYc = Matrix(arrYc, m, n);
        auto matXd = Matrix(arrXd, m, n);
        auto matXd3 = Matrix(arrXd3, m, n);
        
        auto matZd3c1 = Matrix(arrZd3c1, m, n);
        auto matZdc1 = Matrix(arrZdc1, m, n);
        
        auto matZd3c2 = Matrix(arrZd3c2, m, n);
        auto matZdc2 = Matrix(arrZdc2, m, n);
        
        matXd3.gemm(matYc, matZd3c1);
        matXd.gemm(matYc, matZdc1);

        auto dmatXd = DiagMatrix(matXd);
        auto d3matXd3 = DiagMatrix(matXd3);

        dmatXd.gemm(matYc, matZd3c2);
        std::cout << "diag * mat equal: " << compare(arrZdc1, arrZd3c2, m*n) << std::endl;
        d3matXd3.gemm(matYc, matZd3c2);
        std::cout << "diag * mat equal: " << compare(arrZd3c1, arrZd3c2, m*n) << std::endl;
    }
}

