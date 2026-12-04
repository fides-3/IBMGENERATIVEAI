# render_template...loads and displays html files in the browser
# request...retrieves info sent by a user through an HTTP request


from flask import Flask,render_template,request

my_app=Flask("My First Application")

# this is a route decorator..../sample/ is the URL path
@my_app.route('/sample/')
def get_sample_html():
    # this tells flask to find and display sample.html
    return render_template('sample.html')

# this url path accepts a username
@my_app.route('/user/<username>',methods=['GET'])
def greet_user(username):

    # this loads result.html and passes the username to the html template
    return render_template("result.html",username=username)


# this route greets user but retrieves username differently
@my_app.route('/user',methods=['GET'])
def greet_user_based_on_req():

    # request--rep the current HTTP request
    # args--accesses query parameters supplied in the URL
    # .get("username")--retrieves the value associated with the key username
    # user_name stores the retrieved value
    user_name=request.args.get("username")
    return render_template("result.html",username=user_name)

if __name__=="__main__":
 my_app.run(debug=True)

