"""Run all Tensor Fox tests and return a nonzero exit status on failure."""
import os
import sys
import unittest


class ShortResult(unittest.TextTestResult):
    def getDescription(self, test):
        if hasattr(test, "test_case") and hasattr(test, "_subDescription"):
            return f"{test.test_case._testMethodName} {test._subDescription()}"
        return getattr(test, "_testMethodName", str(test))


    def startTest(self, test):
        self.grouped = False
        self.in_order = False
        super().startTest(test)

    def start_order(self, order):
        if not self.grouped:
            self.stream.writeln()
            self.grouped = True
        self.in_order = True
        self.before = (len(self.failures), len(self.errors), len(self.skipped))
        self.stream.write(f"    L={order:<2} ... ")
        self.stream.flush()

    def finish_order(self):
        failures, errors, skipped = self.before
        status = ('ERROR' if len(self.errors) > errors else
                  'FAIL' if len(self.failures) > failures else
                  'skipped' if len(self.skipped) > skipped else 'ok')
        self.stream.writeln(status)
        self.stream.flush()
        self.in_order = False
        self._newline = True

    def addSubTest(self, test, subtest, err):
        if self.in_order:
            unittest.TestResult.addSubTest(self, test, subtest, err)
        else:
            super().addSubTest(test, subtest, err)

    def addSuccess(self, test):
        if self.grouped:
            unittest.TestResult.addSuccess(self, test)
        else:
            super().addSuccess(test)

    def addSkip(self, test, reason):
        if self.in_order:
            unittest.TestResult.addSkip(self, test, reason)
        else:
            super().addSkip(test, reason)


def main():
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'

    import TensorFox as tfx
    import numba
    numba.set_num_threads(1)

    print(f'Tensor Fox {tfx.__version__} | JIT: {not numba.config.DISABLE_JIT}', flush=True)
    print(f'Package: {tfx.__file__}', flush=True)

    modules = ('simple_tensor_cpd_options', 'tensor_train_cpd', 'condition_number',
               'sparse_tensors', 'regression_tests', 'core_solver_tests', 'compression_core_tests')
    suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
    result = unittest.TextTestRunner(verbosity=2, resultclass=ShortResult).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
