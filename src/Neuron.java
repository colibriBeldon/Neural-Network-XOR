import java.util.ArrayList;


class Neuron { // Define Neuron

    public int outputs;
    private final int m_myIndex;// Index of the Neuron
    double m_gradient;// Gradient
    double m_outputVal;// Output Value
    public ArrayList<Connection> m_outputWeights = new ArrayList<>(); // Connection Struct of outputWeights
    private static double randomWeight(){
        return (Math.random()/ (double) (Integer.MAX_VALUE));}// Function for random double between 0 and 1

    private static final double eta = 0.15;//Change depending on the train rate(overall net train rate)(0 to 1)
    private static final double alpha =0.5;//Change depending on desired momentum for each change of the layers(0 to 1)

    //Constructor
    Neuron(int numOutputs,int myIndex)
    {
        m_myIndex=myIndex;
        numOutputs = outputs; //outputs is so that the SetNum_Outputs function can set the value of numOutputs.

        for (int c=0;c<numOutputs;c++){ // Loop for connections
            Connection connection = new Connection();
            connection.weights = randomWeight();
            m_outputWeights.add(connection);
        }// c loop END

    }



    public void SetNum_Outputs(int value){// Function to set amout of outputs in each Neuron
        outputs = value;
    }
    public void SetOutputVal (double val){m_outputVal = val;};//Set Output

    public double GetOutputVal () {return(m_outputVal);}// Get Output



    public void updateInputWeights(ArrayList<Neuron> prevLayer){
        // The weigths to be modified are in the Connections container
        //in the neurons in the preceding layer
        for (int n=0; n< prevLayer.size();n++){
            double oldDeltaWeight = prevLayer.get(n).m_outputWeights.get(m_myIndex).deltaWeights;

            double newDeltaWeight =
                    //individual input. Magnified by the gradient and train rate
                    eta//LearningRate
                            * prevLayer.get(n).GetOutputVal()// times the output val
                            * m_gradient// * times the gradient
                            // Add Momentum = a fraction of the previous delta weight
                            + alpha //Momentum rate
                            * oldDeltaWeight;

            prevLayer.get(n).m_outputWeights.get(m_myIndex).deltaWeights = newDeltaWeight; //change delta weight
            prevLayer.get(n).m_outputWeights.get(m_myIndex).weights += newDeltaWeight;// add delta weight to the weight of the neuron

        }// n loop END

    }//updateInputWeights END

    public double sumDOW(ArrayList<Neuron> nextLayer) {
        //return value
        double sum = 0.0;
        // sum out contributions of the errors at the nodes we feed
        for (int n = 0; n < nextLayer.size() - 1; n++) {
            sum += (m_outputWeights.get(n).weights * nextLayer.get(n).m_gradient);

        }//n loop END
        return (sum);
    }
    void calcHiddenGradients(ArrayList<Neuron> nextLayer){

        double dow = sumDOW(nextLayer);
        m_gradient = dow * transferFunctionDerivative(m_outputVal);
    }// END calcHidden

    void calcOutputGradients(double targetVals){

        double delta = (targetVals - m_outputVal);
        m_gradient = delta * transferFunctionDerivative(m_outputVal);

    }//END calcOut

    double transferFunction(double x){//Define the function
        // This example is with a hyperbolix Tangent function (Here goes the math ex.Sigmoid= between -1 and +1) IMPIRTANT: the training data must be between what the math can make
        return(Activations.Sigmoid(x));//SigmoidFunktion
    }//Neur transferFunction END

    double transferFunctionDerivative(double x){//Define the function
        return (Activations.SigmoidDerivative(x));// Slope /Derivative
    };

    void feedForward(ArrayList<Neuron> prevLayer){// Define the function in Neuronclass

        double sum =0.0;

        // loop thrue all of the neurons in the prev layer and return the sum of them
        for (int n=0;n<prevLayer.size();n++)
        {

            sum += prevLayer.get(n).GetOutputVal()*//Value
                    prevLayer.get(n).m_outputWeights.get(m_myIndex).weights;//Times it by its connection Weight
        }// for n END;

        m_outputVal = transferFunction(sum);

}//Neuron feed Forward END



































}
