public class Activations {
    public static double Sigmoid(double x) {//Sigmoid function
        return (1.0 / (1.0 + Math.exp(-x)) );
    }

    public static double SigmoidDerivative(double s) {
        return s * (1.0 - s);
    }

}
