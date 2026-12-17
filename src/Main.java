

// https://www.youtube.com/watch?v=sK9AbJ4P8ao&t=2553s

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class Main{
    public static void main() {

        ArrayList<Integer> topology = new ArrayList<>(List.of(2, 4, 1));
        Net myNet = new Net(topology);

        double[][] inputs  = { {0, 0}, {0, 1}, {1, 0}, {1, 1} };
        double[]   targets = {0,1,1,0};

        ArrayList<Double> inputVals  = new ArrayList<>();
        ArrayList<Double> targetVals = new ArrayList<>();
        ArrayList<Double> resultVals = new ArrayList<>();

        Random rand = new Random();

        for (int pass = 0; pass < 1000000; pass++) {
            int r = rand.nextInt(4); // random what input gets

            inputVals.clear();
            inputVals.add(inputs[r][0]);
            inputVals.add(inputs[r][1]);
            myNet.feedForward(inputVals);

            myNet.getResults(resultVals);

            targetVals.clear();
            targetVals.add(targets[r]);
            myNet.backProp(targetVals);

            if (pass % 1000 == 0) {
                System.out.printf("pass %d: %s -> %.3f (mål %.0f)%n",
                        pass, inputVals, resultVals.get(0), targets[r]);
            }
        }


    };

}
