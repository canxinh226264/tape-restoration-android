package org.tensorflow.lite

/**
 * Bridge to the package-private `InterpreterImpl.getExecutionPlanLength()`.
 *
 * It is the only way the Java API exposes how many nodes are left after a delegate has replaced
 * its share of the graph, so the app can *measure* which ops run on the GPU instead of assuming it.
 */
object ExecutionPlan {
    fun length(interpreter: Interpreter): Int = interpreter.executionPlanLength
}
