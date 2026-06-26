from car_manuals_name_list import MANUAL_NAMES


Faiss_Search_Dec = {
    "type": "function",
    "name": "Faiss_Search",
    "description": "Similarity search from car manuals",
    "parameters": {
        "type": "object",
        "properties": {
            "car": {
                "type": "string",
                "enum": MANUAL_NAMES,
                "description": "car identifier string made from <manufacturer-model-year>, e.g. 'vw-id4-2024', 'audi-a1-2022' ",
            },
            "search": {
                "type": "string",
                "description": "The content to be searched in vector database",
            },
        },
        "required": ["car", "search"],
    },
}

Image_Extract_Dec = {
    "type": "function",
    "name": "Image_Search",
    "description": "Image extraction from car manuals using figure numbers if any included in similarity search result",
    "parameters": {
        "type": "object",
        "properties": {
            "car": {
                "type": "string",
                "enum": MANUAL_NAMES,
                "description": "car identifier string made from <manufacturer-model-year>, e.g. 'vw-id4-2024', 'audi-a1-2022' ",
            },
            "indexes": {
                "type": "array",
                "description": "The array for integers as indexes of manuals",
                "items": {"type": "integer"},
            },
        },
        "required": ["car", "indexes"],
    },
}
