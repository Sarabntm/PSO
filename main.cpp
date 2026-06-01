#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <iomanip>

using namespace std;

const double BOUND_LOW = -5.12;
const double BOUND_HIGH = 5.12;
const int DIMENSIONS = 5;
const int POP_SIZE = 30;
const int MAX_ITERATIONS = 100;

const double W = 0.5;
const double C1 = 1.5;
const double C2 = 1.5;

double objectiveFunction(const vector<double>& x) {
    double sum = 0.0;
    for (double val : x) {
        sum += val * val;
    }
    return sum;
}

int main() {
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<double> dis_pos(BOUND_LOW, BOUND_HIGH);
    uniform_real_distribution<double> dis_vel(-1.0, 1.0);
    uniform_real_distribution<double> dis_rand(0.0, 1.0);

    vector<vector<double>> X(POP_SIZE, vector<double>(DIMENSIONS));
    vector<vector<double>> V(POP_SIZE, vector<double>(DIMENSIONS));
    vector<vector<double>> pbest(POP_SIZE, vector<double>(DIMENSIONS));
    vector<double> pbest_fitness(POP_SIZE);

    vector<double> gbest(DIMENSIONS);
    double gbest_fitness = numeric_limits<double>::max();

    for (int i = 0; i < POP_SIZE; ++i) {
        for (int d = 0; d < DIMENSIONS; ++d) {
            X[i][d] = dis_pos(gen);
            V[i][d] = dis_vel(gen);
            pbest[i][d] = X[i][d];
        }
        pbest_fitness[i] = objectiveFunction(X[i]);

        if (pbest_fitness[i] < gbest_fitness) {
            gbest_fitness = pbest_fitness[i];
            gbest = pbest[i];
        }
    }

    for (int iter = 0; iter < MAX_ITERATIONS; ++iter) {
        for (int i = 0; i < POP_SIZE; ++i) {
            for (int d = 0; d < DIMENSIONS; ++d) {
                double r1 = dis_rand(gen);
                double r2 = dis_rand(gen);

                V[i][d] = (W * V[i][d]) + 
                          (C1 * r1 * (pbest[i][d] - X[i][d])) + 
                          (C2 * r2 * (gbest[d] - X[i][d]));

                X[i][d] = X[i][d] + V[i][d];

                if (X[i][d] < BOUND_LOW) X[i][d] = BOUND_LOW;
                if (X[i][d] > BOUND_HIGH) X[i][d] = BOUND_HIGH;
            }

            double current_fitness = objectiveFunction(X[i]);

            if (current_fitness < pbest_fitness[i]) {
                pbest_fitness[i] = current_fitness;
                pbest[i] = X[i];
            }

            if (current_fitness < gbest_fitness) {
                gbest_fitness = current_fitness;
                gbest = X[i];
            }
        }

        if ((iter + 1) % 10 == 0) {
            cout << "Iteration [" << (iter + 1) << "/" << MAX_ITERATIONS 
                 << "] -> Best Fitness: " << scientific << setprecision(6) << gbest_fitness << endl;
        }
    }

    cout << "\n==================================================" << endl;
    cout << "PSO Optimization Finished Successfully (C++)!" << endl;
    cout << "Best Solution Found (X): [";
    for (int i = 0; i < DIMENSIONS; ++i) {
        cout << fixed << setprecision(4) << gbest[i];
        if (i < DIMENSIONS - 1) cout << ", ";
    }
    cout << "]" << endl;
    cout << "Best Fitness Value (Minimum): " << scientific << setprecision(6) << gbest_fitness << endl;
    cout << "==================================================" << endl;

    return 0;
}
