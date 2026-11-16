import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "Manga.MaskCheckpoint.Refresh",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MangaMaskCheckpoint") return;

        const previous = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            previous?.apply(this, arguments);
            const filename = message?.manga_mask_file?.[0];
            if (!filename) return;

            const imageSlot = this.inputs?.findIndex((input) => input.name === "edited_image") ?? -1;
            const maskSlot = this.inputs?.findIndex((input) => input.name === "edited_mask") ?? -1;
            const imageNode = imageSlot >= 0 ? this.getInputNode(imageSlot) : null;
            const maskNode = maskSlot >= 0 ? this.getInputNode(maskSlot) : null;
            if (!imageNode || imageNode !== maskNode || imageNode.comfyClass !== "LoadImage") {
                console.warn("Manga mask: connect both IMAGE and MASK from the same LoadImage node to refresh it.");
                return;
            }

            const widget = imageNode.widgets?.find((item) => item.name === "image");
            if (!widget || typeof widget.callback !== "function") {
                console.error("Manga mask: could not refresh the connected LoadImage widget.");
                return;
            }
            const values = widget.options?.values;
            if (Array.isArray(values) && !values.includes(filename)) values.push(filename);
            const oldValue = widget.value;
            widget.value = filename;
            widget.callback(filename);
            imageNode.onWidgetChanged?.(widget.name, filename, oldValue, widget);
            imageNode.setDirtyCanvas(true, true);
        };
    },
});
