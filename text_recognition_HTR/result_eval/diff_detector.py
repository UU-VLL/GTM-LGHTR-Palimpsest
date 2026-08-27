import csv

def print_diff(g_ahtr_path, ahtr_path):
    with open(g_ahtr_path, newline = "") as csvfile:
        g_ahtr_out = list(csv.reader(csvfile))
    with open(ahtr_path, newline = "") as csvfile:
        ahtr_out = list(csv.reader(csvfile))

    print("### [G] marks a correct pred by only G-AHTR, [A] by only AHTR")

    for g_ahtr, ahtr in zip(g_ahtr_out, ahtr_out):
        if g_ahtr[0] != ahtr[0]:
            print(f"Mismatched gt text: {g_ahtr} from g-ahtr, {ahtr} from ahtr.")
        if g_ahtr[1] != ahtr[1]:
            if g_ahtr[1] == g_ahtr[0]:
                tail = "[G]"
            elif ahtr[1] == ahtr[0]:
                tail = "[A]"
            else:
                tail = ""
            print(f"gt: {g_ahtr[0]}, \t\tahtr: {ahtr[1]}, \t\tg-ahtr: {g_ahtr[1]} {tail}")


g_ahtr_path = "result_eval/SaintGall/cDDM/AHTR/preds.csv"
ahtr_path = "result_eval/SaintGall/cDDM/G-AHTR-nl/preds.csv"

print_diff(g_ahtr_path, ahtr_path)
