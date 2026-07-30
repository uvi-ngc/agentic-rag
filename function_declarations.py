from car_manuals_name_list import MANUAL_LIST

MANUAL_NAMES = MANUAL_LIST().manual_fetcher()

Faiss_Text_Search_Dec = {
    "type": "function",
    "name": "Faiss_Text_Search",
    "description": "Similarity search from car manuals",
    "parameters": {
        "type": "object",
        "properties": {
            "car": {
                "type": "string",
                "enum": MANUAL_NAMES,
                "description": "car identifier string made from <manufacturer-model-year>, e.g. 'vw_id4_2024', 'audi_a1_2022' ",
            },
            "search": {
                "type": "string",
                "description": "The content to be searched in vector database",
            },
        },
        "required": ["car", "search"],
    },
}

Faiss_Image_Search_Dec = {
    "type": "function",
    "name": "Faiss_Img_Search",
    "description": "Image extraction and displaying from car manuals using text",
    "parameters": {
        "type": "object",
        "properties": {
            "car": {
                "type": "string",
                "enum": MANUAL_NAMES,
                "description": "car identifier string made from <manufacturer-model-year>, e.g. 'vw_id4_2024', 'audi_a1_2022' ",
            },
            "search": {
                "type": "string",
                "description": "The content to be searched in vector database",
            },
        },
        "required": ["car", "search"],
    },
}

Context_Relevant_Image_Dec = {}
