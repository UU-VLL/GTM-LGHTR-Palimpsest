import os

import numpy as np

print("######### mean (std) #########")

for data_set in ["MNIST", "SaintGall"]:
    for data_version in ["undertext", "combined", "pix2pix", "cDDM"]:
        print(f"--------- {data_set}, {data_version} ---------")
        for model in ["AHTR", "G-AHTR-nl"]:
            print(f"\t{model}")
            print("\t\tWAcc\t\tWER\t\tCER\t\tNorm ED")
            for metric in ["accuracy", "cer", "norm_ed"]:
                PATH = os.path.join("result_eval", data_set, data_version, model, f"{metric}.csv")

                match metric:
                    case "accuracy":
                        if os.path.isfile(PATH):
                            acc = np.loadtxt(PATH)
                            wer = [100 - v for v in acc]
                            print("\t\t", f"{np.mean(acc):.2f}", 
                                  f"({np.std(acc):.2f})",
                                  "\t", f"{np.mean(wer):.2f}", 
                                  f"({np.std(wer):.2f})",
                                  end = "")
                        else:
                            print("\t\t- - \t\t- - \t", end = "")
                    case "cer":
                        if os.path.isfile(PATH):
                            cer = np.loadtxt(PATH) * 100
                            print("\t", f"{np.mean(cer):.2f}", 
                                  f"({np.std(cer):.2f})",
                                  end = "")
                        else:
                            print("\t- - \t", end = "")
                    case "norm_ed":
                        if os.path.isfile(PATH):
                            norm_ed = np.loadtxt(PATH)
                            print("\t", f"{np.mean(norm_ed):.4f}", 
                                  f"({np.std(norm_ed):.4f})")
                        else:
                            print("\t- -")
                
