#pragma once

#include "vector.h"
#include "utils.h"

template <typename T>
class ZeroMatrix;

template <typename T>
class DiagMatrix;

template <typename T>
class Diag3Matrix;

template <typename T>
class Matrix : public Vector<T> {

public:
    Matrix(T *data, size_t rows, size_t cols) : Vector<T>(data, cols*rows),
        _m(rows), _k(cols) { }

    size_t cols() const { return _m; }

    size_t rows() const { return _k; }

    Vector<T> row(size_t n) const { return Vector<T>(this->data()+_m*n, _m); }

    virtual void gemm(const Matrix<T> &o, Matrix<T> &r) const {
        if (auto* oz = dynamic_cast<const ZeroMatrix<T>*>(&o)) {
            this->gemm(*oz, r);
            return;
        }

        if (auto* od = dynamic_cast<const DiagMatrix<T>*>(&o)) {
            this->gemm(*od, r);
            return;
        }

        if (auto* od3 = dynamic_cast<const Diag3Matrix<T>*>(&o)) {
            this->gemm(*od3, r);
            return;
        }
        std::cout << "mat * mat" << std::endl;

        for (int i = 0; i < _k; ++i) {
            for (int j = 0; j < o._m; ++j) {
                T sum = 0.0f;
                for (int k = 0; k < _m; ++k) {
                    sum += this->data()[i * _m + k] * o.data()[k * o._m + j];
                }
                r.data()[i * o._m + j] = sum;
            }
        }
    }

    void gemm(const ZeroMatrix<T> &o, Matrix<T> &r) const {
        std::cout << "mat * zero" << std::endl;
        auto* rd = static_cast<DiagMatrix<T>*>(&r);
    }

    virtual void gemm(const DiagMatrix<T> &o, Matrix<T> &r) const {
        std::cout << "mat * diag" << std::endl;
        for (int i = 0; i < o._m; ++i) {
            for (int j = 0; j < o._k; ++j) {
                r.data()[i * o._k + j] = this->data()[i * _k + j] * o.data()[j * o._k + j];
            }
        }
    }

    virtual void gemm(const Diag3Matrix<T> &o, Matrix<T> &r) const {
        std::cout << "mat * diag3" << std::endl;
        for (int i = 0; i < this->cols(); ++i) {
            for (int j = 0; j < o.cols(); ++j) {
                T sum = this->data()[i * this->cols() + j] * o.data()[i * this->cols() + i];
                if(i > 0) {
                    sum += this->data()[(i-1) * this->cols() + j] * o.data()[i * this->cols() + (i-1)];
                }
                if(i < this->cols() - 1) {
                    sum += this->data()[(i+1) * this->cols() + j] * o.data()[i * this->cols() + (i+1)];
                }

                r.data()[i * o.cols() + j] = sum;
            }
        }
    }

    void print() const override {
        std::cout << "[";
        for (size_t i = 0; i < _k; i++) {
            this->row(i).print();
            if (i != _k - 1) {
                std::cout << ",";
                std::cout << std::endl;
            }
        }
        std::cout << "]";
        std::cout << std::endl;
    }

protected:
    size_t _m, _k;
};

template <typename T>
class Diag3Matrix : public Matrix<T> {
public:
    Diag3Matrix(Matrix<T> mat) : Matrix<T>(mat) {}

    virtual void gemm(const Diag3Matrix<T> &o, Matrix<T> &r) const override {
        std::cout << "diag3 * diag3" << std::endl;
        Utils::fill_array<T>(r.data(), r.size());

        for (int i = 0; i < this->cols(); ++i) {
            // (x, x)
            T sumxx = this->data()[i * this->cols() + i] * o.data()[i * this->cols() + i];
            if(i > 0) {
                sumxx += this->data()[i * this->cols() + (i-1)] * o.data()[(i-1) * this->cols() + i];
            }
            if(i < this->cols() - 1) {
                sumxx += this->data()[i * this->cols() + (i+1)] * o.data()[(i+1) * this->cols() + i];
                // (x, x+1)
                r.data()[i * this->cols() + (i+1)] = this->data()[i * this->cols() + i] * o.data()[i * this->cols() + (i+1)] + this->data()[i * this->cols() + (i+1)] * o.data()[(i+1) * this->cols() + (i+1)];
                // (x+1, x)
                r.data()[(i+1) * this->cols() + i] = this->data()[(i+1) * this->cols() + i] * o.data()[i * this->cols() + i] + this->data()[(i+1) * this->cols() + (i+1)] * o.data()[i * this->cols() + (i+1)];
            }
            if(i < this->cols() - 2) {
                // (x, x+2)
                r.data()[i * this->cols() + (i+2)] = this->data()[i * this->cols() + (i+1)] * o.data()[(i+2) * this->cols() + (i+1)];
                // (x+2, x)
                r.data()[(i+2) * this->cols() + i] = this->data()[(i+2) * this->cols() + (i+1)] * o.data()[i * this->cols() + (i+1)];
            }

            r.data()[i * this->cols() + i] = sumxx;
        }
    } 

    virtual void gemm(const Matrix<T> &o, Matrix<T> &r) const override {
        if (auto* od = dynamic_cast<const DiagMatrix<T>*>(&o)) {
            this->gemm(*od, r);
            return;
        }

        if (auto* od3 = dynamic_cast<const Diag3Matrix<T>*>(&o)) {
            this->gemm(*od3, r);
            return;
        }

        std::cout << "diag3 * mat" << std::endl;
        for (int i = 0; i < this->cols(); ++i) {
            for (int j = 0; j < o.cols(); ++j) {
                T sum = this->data()[i * this->cols() + i] * o.data()[i * this->cols() + j];
                if(i > 0) {
                    sum += this->data()[i * this->cols() + (i-1)] * o.data()[(i-1) * this->cols() + j];
                }
                if(i < this->cols() - 1) {
                    sum += this->data()[i * this->cols() + (i+1)] * o.data()[(i+1) * this->cols() + j];
                }

                r.data()[i * o.cols() + j] = sum;
            }
        }
    } 
    
    virtual void gemm(const DiagMatrix<T> &o, Matrix<T> &r) const override {
        if (auto* rd3 = static_cast<Diag3Matrix<T>*>(&r)) {
            this->gemm(o, *rd3);
            return;
        }

        this->gemm(o, r);    
    }

    void gemm(const DiagMatrix<T> &o, Diag3Matrix<T> &r) const {
        std::cout << "diag3 * diag" << std::endl;
        for (int i = 0; i < this->cols(); ++i) {
            r.data()[i * this->cols() + i] = this->data()[i * this->cols() + i] * o.data()[i * this->cols() + i];
            if(i < this->cols() - 1) {
                r.data()[i * this->cols() + (i+1)] = this->data()[i * this->cols() + (i+1)] * o.data()[(i+1) * this->cols() + (i+1)];
                r.data()[(i+1) * this->cols() + i] = this->data()[(i+1) * this->cols() + i] * o.data()[i * this->cols() + i];
            }
        }
    } 
};


template <typename T>
class DiagMatrix : public Matrix<T> {
public:
    DiagMatrix(Matrix<T> mat) : Matrix<T>(mat) {}

    void gemm(const DiagMatrix<T> &o, DiagMatrix<T> &r) const {
        std::cout << "diag * diag" << std::endl;
        Utils::fill_array<T>(r.data(), r.size());

        for (int i = 0; i < this->cols(); ++i) {
            r.data()[i * this->cols() + i] = this->data()[i * this->cols() + i] * o.data()[i * this->cols() + i];
        }
    }

    void gemm(const Diag3Matrix<T> &o, Diag3Matrix<T> &r) const {
        std::cout << "diag * diag3" << std::endl;
        Utils::fill_array<T>(r.data(), r.size());

        for (int i = 0; i < this->cols(); ++i) {
            r.data()[i * this->cols() + i] = this->data()[i * this->cols() + i] * o.data()[i * this->cols() + i];
            if(i < this->cols() - 1) {
                r.data()[i * this->cols() + (i+1)] = this->data()[i * this->cols() + i] * o.data()[i * this->cols() + (i+1)];
                r.data()[(i+1) * this->cols() + i] = this->data()[(i+1) * this->cols() + (i+1)] * o.data()[(i+1) * this->cols() + i];
            }
        }
    } 


    virtual void gemm(const DiagMatrix<T> &o, Matrix<T> &r) const override {
        if (auto* rd = static_cast<DiagMatrix<T>*>(&r)) {
            this->gemm(o, *rd);
            return;
        }

        return this->gemm(o, r);
    }

    virtual void gemm(const Diag3Matrix<T> &o, Matrix<T> &r) const override {
        if (auto* rd = static_cast<Diag3Matrix<T>*>(&r)) {
            this->gemm(o, *rd);
            return;
        }

        return this->gemm(o, r);
    }

    virtual void gemm(const Matrix<T> &o, Matrix<T> &r) const override {
        if (auto* od = dynamic_cast<const DiagMatrix<T>*>(&o)) {
            std::cout << "diag * diag?" << std::endl;
            this->gemm(*od, r);
            return;
        }

        if (auto* od3 = dynamic_cast<const Diag3Matrix<T>*>(&o)) {
            this->gemm(*od3, r);
            return;
        }

        std::cout << "diag * mat" << std::endl;
        for (int i = 0; i < this->cols(); ++i) {
            for (int j = 0; j < o.cols(); ++j) {
                r.data()[i * o.cols() + j] = this->data()[i * this->cols() + i] * o.data()[i * o.cols() + j];
            }
        }
    } 
};

template <typename T>
class ZeroMatrix : public Matrix<T> {
public:
    ZeroMatrix(Matrix<T> mat) : Matrix<T>(mat) {}

    virtual void gemm(const Matrix<T> &o, Matrix<T> &r) const override {
        std::cout << "zero * mat" << std::endl;
        Utils::fill_array<T>(r.data(), r.size());
        auto* rd = static_cast<DiagMatrix<T>*>(&r);
    }
};