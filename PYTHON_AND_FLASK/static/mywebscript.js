async function callRoute(route) {
    const num1 = document.getElementById("num1").value;
    const num2 = document.getElementById("num2").value;

    try {
        const response = await fetch(`/${route}?num1=${num1}&num2=${num2}`);
        const text = await response.text();
        document.getElementById("system_response").innerHTML = text;
    } catch (error) {
        document.getElementById("system_response").innerHTML = "Something went wrong";
    }
}

function runAddition() { callRoute("sum"); }
function runSubtraction() { callRoute("sub"); }
function runMultiplication() {callRoute("mul");}
