import re


def Extract_Tool_Calls(text):
    def cast(v):
        try:
            return int(v)
        except:  # noqa: E722
            try:
                return float(v)
            except:  # noqa E722
                return {"true": True, "false": False}.get(v.lower(), v.strip("'\""))

    return [
        {
            "name": name,
            "arguments": {
                k: cast((v1 or v2).strip())
                for k, v1, v2 in re.findall(
                    r'(\w+):(?:<\|"\|>(.*?)<\|"\|>|([^,}]*))', args
                )
            },
        }
        for name, args in re.findall(
            r"<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>", text, re.DOTALL
        )
    ]


def Regex_Fig(model_resp: str) -> list[int]:
    indexList = list()
    regexList = re.findall(r"Fig. (\d+)", model_resp)
    for figStr in regexList:
        try:
            indexList.append(int(figStr))
        except:  # noqa E722
            continue
    return indexList


if __name__ == "__main__":
    pass
