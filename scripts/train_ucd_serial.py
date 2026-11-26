"""串行训练 SVUH-UCD 的完整教师和 0.5 缺失学生。"""
from train_three_datasets_serial import main


if __name__ == '__main__':
    main(('ucd',))
