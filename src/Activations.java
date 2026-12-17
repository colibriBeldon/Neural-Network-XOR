public class Activations {
    public static double Sigmoid(double x) {//Sigmoid function
        return (1.0 / (1.0 + MathExp(-x)) );
    }

    public static double SigmoidDerivative(double x) {
        double expNegX = MathExp(-x);
        return expNegX / MathPow(1.0 + expNegX, 2);
    }

}
