#!/bin/bash

if [ ! -z $1 ]
then
    # Run selected tests
    echo 'Run unittests with pattern '$1':'
    ./run_tests.py --unit --runslow --num_cores auto --pattern "$1" -- -rsx
else
    # Run all tests, even if they are marked as slow
    echo 'Run all unittests:'
    ./run_tests.py --unit  --runslow --num_cores auto -- -rsx
fi
