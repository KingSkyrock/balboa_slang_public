import argparse
import hw1
import hw2
import hw3
import hw4
import final

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('-width', type=int, default=640)
    parser.add_argument('-height', type=int, default=480)
    parser.add_argument("-output", type=str)
    subparsers = parser.add_subparsers(dest="hw", required=True)
    # HW 1.1
    p = subparsers.add_parser("1_1")
    p.add_argument('-center', type=float, nargs=2, default=[320, 240])
    p.add_argument('-radius', type=float, default=100)
    p.add_argument('-color', type=float, nargs=3, default=[1.0, 0.5, 0.5])
    p.set_defaults(func=hw1.hw1_1)
    # HW 1.2
    p = subparsers.add_parser("1_2")
    p.add_argument('-points', type=float, nargs='+', required=True)
    p.add_argument('--closed', action="store_true")
    p.add_argument('-fill_color', type=float, nargs=3)
    p.add_argument('-stroke_color', type=float, nargs=3)
    p.add_argument('-stroke_width', type=float, default=1.0)
    p.set_defaults(func=hw1.hw1_2)
    # HW 1.3
    p = subparsers.add_parser("1_3")
    p.add_argument('scene')
    p.set_defaults(func=hw1.hw1_3)
    # HW 1.4
    p = subparsers.add_parser("1_4")
    p.add_argument('scene')
    p.set_defaults(func=hw1.hw1_4)
    # HW 1.5
    p = subparsers.add_parser("1_5")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw1.hw1_5)
    # HW 1.6
    p = subparsers.add_parser("1_6")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw1.hw1_6)
    # HW 1.7
    p = subparsers.add_parser("1_7")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw1.hw1_7)
    # HW 1.8
    p = subparsers.add_parser("1_8")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw1.hw1_8)

    # HW 2.1
    p = subparsers.add_parser("2_1")
    p.add_argument('-p0', type=float, nargs=3, default=[0, 0, -1])
    p.add_argument('-p1', type=float, nargs=3, default=[1, 0, -1])
    p.add_argument('-p2', type=float, nargs=3, default=[0, 1, -1])
    p.add_argument('-s', type=float, default=1)
    p.add_argument('-color', type=float, nargs=3, default=[1.0, 0.5, 0.5])
    p.set_defaults(func=hw2.hw2_1)
    # HW 2.2
    p = subparsers.add_parser("2_2")
    p.add_argument('mesh')
    p.add_argument('-s', type=float, default=1)
    p.set_defaults(func=hw2.hw2_2)
    # HW 2.3
    p = subparsers.add_parser("2_3")
    p.add_argument('scene')
    p.set_defaults(func=hw2.hw2_3)
    # HW 2.4
    p = subparsers.add_parser("2_4")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw2.hw2_4)
    # HW 2.5
    p = subparsers.add_parser("2_5")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw2.hw2_5)
    # HW 2.6
    p = subparsers.add_parser("2_6")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw2.hw2_6)
    # HW 2.7
    p = subparsers.add_parser("2_7")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw2.hw2_7)

    # HW 3.1
    p = subparsers.add_parser("3_1")
    p.add_argument('scene')
    p.set_defaults(func=hw3.hw3_1)
    # HW 3.2
    p = subparsers.add_parser("3_2")
    p.add_argument('scene')
    p.set_defaults(func=hw3.hw3_2)
    # HW 3.3
    p = subparsers.add_parser("3_3")
    p.add_argument('scene')
    p.set_defaults(func=hw3.hw3_3)
    # HW 3.4
    p = subparsers.add_parser("3_4")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw3.hw3_4)
    # HW 3.5
    p = subparsers.add_parser("3_5")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw3.hw3_5)
    # HW 3.6
    p = subparsers.add_parser("3_6")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.set_defaults(func=hw3.hw3_6)

    # HW 4
    for part, func in [
        ("4_1", hw4.hw4_1),
        ("4_2", hw4.hw4_2),
        ("4_3", hw4.hw4_3),
        ("4_4", hw4.hw4_4),
        ("4_5", hw4.hw4_5),
        ("4_6", hw4.hw4_6)
    ]:
        p = subparsers.add_parser(part)
        p.add_argument('scene')
        p.add_argument('-output', type=str, default=argparse.SUPPRESS)
        p.add_argument('-duration', type=float, default=6.0)
        p.add_argument('-fps', type=int, default=30)
        p.set_defaults(func=func)

    # Final project
    p = subparsers.add_parser("final")
    p.add_argument('scene')
    p.add_argument('-time', type=float, default=0)
    p.add_argument('-output', type=str, default=argparse.SUPPRESS)
    p.add_argument('-duration', type=float, default=None)
    p.add_argument('-fps', type=int, default=30)
    p.set_defaults(func=final.final)

    args = parser.parse_args()
    args.func(args)
